#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <cmath>
#ifdef SF_HAS_CLAP
 #include <clap-juce-extensions/clap-juce-extensions.h>
#endif

SerumFinderAudioProcessor::SerumFinderAudioProcessor(bool trackInputEffect)
    : AudioProcessor(trackInputEffect
                         ? BusesProperties().withInput("Input", juce::AudioChannelSet::stereo(), true)
                                            .withOutput("Output", juce::AudioChannelSet::stereo(), true)
                         : BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      trackEffect(trackInputEffect)
{
    formatManager.registerBasicFormats();
    previewMixBuffer.setSize(2, 1024, false, true, true);
    smoothedPreviewGain.reset(currentSampleRate, 0.008);
    smoothedPreviewGain.setCurrentAndTargetValue(previewGain.load(std::memory_order_relaxed));
    transportSource.prepareToPlay(1024, currentSampleRate);
}

SerumFinderAudioProcessor::~SerumFinderAudioProcessor()
{
    stopPreview(true);
}

void SerumFinderAudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate > 0.0 ? sampleRate : 48000.0;
    if (trackEffect)
        referenceCapture.prepare(currentSampleRate, getMainBusNumInputChannels());
    const int preparedBlockSize = juce::jmax(1024, samplesPerBlock);
    const juce::ScopedLock sl(previewLock);
    previewMixBuffer.setSize(2, preparedBlockSize, false, true, true);
    smoothedPreviewGain.reset(currentSampleRate, 0.008);
    smoothedPreviewGain.setCurrentAndTargetValue(previewGain.load(std::memory_order_relaxed));
    transportSource.prepareToPlay(preparedBlockSize, currentSampleRate);
    sampler.prepare(currentSampleRate);
    dryGain.reset(currentSampleRate, 0.010);
    dryGain.setCurrentAndTargetValue(midiMode.load(std::memory_order_relaxed) ? 0.0f : 1.0f);
}

void SerumFinderAudioProcessor::releaseResources()
{
    if (trackEffect)
        referenceCapture.prepare(0.0, 0);
    const juce::ScopedLock sl(previewLock);
    transportSource.releaseResources();
}

bool SerumFinderAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto output = layouts.getMainOutputChannelSet();
    if (!trackEffect)
        return output == juce::AudioChannelSet::stereo();
    return layouts.getMainInputChannelSet() == output
        && (output == juce::AudioChannelSet::stereo() || output == juce::AudioChannelSet::mono());
}

void SerumFinderAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    const int numChannels = buffer.getNumChannels();

    if (trackEffect)
        referenceCapture.tap(buffer);
    for (int ch = getTotalNumInputChannels(); ch < numChannels; ++ch)
        buffer.clear(ch, 0, numSamples);

    // MIDI mode runs after the capture tap, so recording still sees the dry input. Passthrough is untouched.
    const bool midiOn = midiMode.load(std::memory_order_relaxed);
    if (midiOn != midiModeApplied)
    {
        midiModeApplied = midiOn;
        dryGain.setTargetValue(midiOn ? 0.0f : 1.0f);
        sampler.allNotesOff();
    }
    if (midiOn || dryGain.isSmoothing() || sampler.isActive())
    {
        dryGain.applyGain(buffer, numSamples);
        if (midiOn)
            sampler.process(midi, buffer, numSamples);
        else
            sampler.process(noMidi, buffer, numSamples); // finishes release tails of notes cut by the switch
    }

    // Capture sees dry audio only. The standalone playback endpoint is an
    // external mix, so no local audition may be added while it is being recorded.
    if (!previewPlayingFlag.load(std::memory_order_acquire)
        || (isStandaloneCapture() && referenceCapture.busy()))
        return;

    // Mix preview playback non-blockingly into the output
    const juce::ScopedTryLock tryLock(previewLock);
    if (tryLock.isLocked())
    {
        if (previewPlayingFlag.load(std::memory_order_acquire) && transportSource.isPlaying() && numChannels > 0)
        {
            smoothedPreviewGain.setTargetValue(previewGain.load(std::memory_order_relaxed));
            // Hosts may send blocks larger than announced in prepareToPlay: mix in slices
            const int chunk = juce::jmax(1, previewMixBuffer.getNumSamples());
            for (int start = 0; start < numSamples; start += chunk)
            {
                const int n = juce::jmin(chunk, numSamples - start);
                previewMixBuffer.clear();
                juce::AudioSourceChannelInfo info(&previewMixBuffer, 0, n);
                transportSource.getNextAudioBlock(info);
                smoothedPreviewGain.applyGain(previewMixBuffer, n);
                if (numChannels == 1)
                {
                    buffer.addFrom(0, start, previewMixBuffer, 0, 0, n, 0.5f);
                    buffer.addFrom(0, start, previewMixBuffer, 1, 0, n, 0.5f);
                }
                else
                    for (int ch = 0; ch < 2; ++ch)
                        buffer.addFrom(ch, start, previewMixBuffer, ch, 0, n, 1.0f);
            }

            if (transportSource.hasStreamFinished() || !transportSource.isPlaying())
            {
                previewPlayingFlag.store(false, std::memory_order_release);
                previewPositionSec.store(0.0, std::memory_order_relaxed);
            }
            else
            {
                previewPositionSec.store(transportSource.getCurrentPosition(), std::memory_order_relaxed);
            }
        }
        else if (previewPlayingFlag.load(std::memory_order_relaxed))
        {
            previewPlayingFlag.store(false, std::memory_order_release);
            previewPositionSec.store(0.0, std::memory_order_relaxed);
        }
    }
}

void SerumFinderAudioProcessor::setSamplerRoot(int note)
{
    samplerRoot.store(juce::jlimit(0, 127, note), std::memory_order_relaxed);
}

void SerumFinderAudioProcessor::loadSamplerSound(const juce::File& file, int rootOverride)
{
    const auto gen = ++samplerLoadGen;
    const int root = rootOverride >= 0 ? rootOverride : getSamplerRoot();
    decodePool.addJob([this, file, gen, root] {
        std::unique_ptr<juce::AudioFormatReader> reader(formatManager.createReaderFor(file));
        if (reader == nullptr || reader->sampleRate <= 0.0 || reader->lengthInSamples < 2)
            return;
        const int len = static_cast<int>(juce::jmin<juce::int64>(reader->lengthInSamples,
                                                                 static_cast<juce::int64>(reader->sampleRate * 60.0)));
        auto sound = std::make_shared<sf::SamplerSound>();
        sound->data.setSize(2, len);
        sound->data.clear();
        reader->read(&sound->data, 0, len, 0, true, true);
        sound->sampleRate = reader->sampleRate;
        if (gen != samplerLoadGen.load())
            return; // a newer request superseded this one
        samplerKeepAlive.push_back(sound);
        if (samplerKeepAlive.size() > 8)
            samplerKeepAlive.erase(samplerKeepAlive.begin());
        sampler.setSound(std::move(sound), root);
    });
}

bool SerumFinderAudioProcessor::isStandaloneCapture() const
{
#if JUCE_WINDOWS
    return wrapperType == wrapperType_Standalone;
#else
    return false;
#endif
}

std::vector<sf::CaptureEndpoint> SerumFinderAudioProcessor::captureEndpoints() const
{
    return isStandaloneCapture() ? sf::ReferenceCapture::endpoints() : std::vector<sf::CaptureEndpoint>();
}

bool SerumFinderAudioProcessor::startReferenceCapture(const juce::String& endpointId)
{
    if (!supportsReferenceCapture() || referenceCapture.busy())
        return false;
    const auto standalone = isStandaloneCapture();
    if (standalone)
        stopPreview(true);
    return referenceCapture.start(standalone, endpointId);
}

void SerumFinderAudioProcessor::stopReferenceCapture()
{
    referenceCapture.stop();
}

bool SerumFinderAudioProcessor::playPreviewFile(const juce::File& wavFile, double startSec, double endSec, double initialPlaySec)
{
    if ((isStandaloneCapture() && referenceCapture.busy()) || !wavFile.existsAsFile())
        return false;

    const double reqStart = juce::jmax(0.0, startSec);
    const double reqEnd = (endSec > reqStart) ? endSec : -1.0;
    const juce::String fullPath = wavFile.getFullPathName();

    {
        const juce::ScopedLock sl(previewLock);
        const bool sameEnd = (reqEnd < 0.0 && cachedRangeEndSec < 0.0)
                             || (reqEnd > 0.0 && cachedRangeEndSec > 0.0 && std::abs(cachedRangeEndSec - reqEnd) < 1e-4);
        if (readerSource != nullptr
            && cachedPreviewPath == fullPath
            && std::abs(cachedRangeStartSec - reqStart) < 1e-4
            && sameEnd)
        {
            const double baseStart = previewRangeStartSec.load(std::memory_order_relaxed);
            const double clipDur = previewDurationSec.load(std::memory_order_relaxed);
            const double targetAbs = (initialPlaySec >= 0.0) ? initialPlaySec : baseStart;
            const double offsetSec = juce::jlimit(0.0, juce::jmax(0.0, clipDur - 0.02), targetAbs - baseStart);
            transportSource.setPosition(offsetSec);
            transportSource.start();
            smoothedPreviewGain.setCurrentAndTargetValue(0.0f);
            smoothedPreviewGain.setTargetValue(previewGain.load(std::memory_order_relaxed));
            previewPositionSec.store(offsetSec, std::memory_order_relaxed);
            previewPlayingFlag.store(true, std::memory_order_release);
            return true;
        }
    }

    std::unique_ptr<juce::AudioFormatReader> reader(formatManager.createReaderFor(wavFile));
    if (reader == nullptr || reader->sampleRate <= 0.0 || reader->lengthInSamples <= 0)
        return false;

    const double sourceRate = reader->sampleRate;
    const juce::int64 totalSamples = reader->lengthInSamples;
    const juce::int64 startSample = (reqStart > 0.0)
                                        ? juce::jlimit<juce::int64>(0, totalSamples - 1, std::llround(reqStart * sourceRate))
                                        : 0;
    const juce::int64 endSample = (reqEnd > reqStart)
                                      ? juce::jlimit<juce::int64>(startSample + 1, totalSamples, std::llround(reqEnd * sourceRate))
                                      : totalSamples;

    // Previews & selected windows are up to ~20-60s: decode slice into memory so processBlock never touches disk
    const juce::int64 maxPreviewSamples = juce::jmax<juce::int64>(
        48000 * 60, static_cast<juce::int64>(std::ceil(sourceRate * 30.0)));
    const int len = static_cast<int>(juce::jmin(endSample - startSample, maxPreviewSamples));
    if (len <= 0)
        return false;
    juce::AudioBuffer<float> data(2, len);
    data.clear();
    reader->read(&data, 0, len, startSample, true, true);
    auto newSource = std::make_unique<juce::MemoryAudioSource>(data, true, false);
    const double actualStartSec = static_cast<double>(startSample) / sourceRate;
    const double clipDurSec = static_cast<double>(len) / sourceRate;
    const double targetAbs = (initialPlaySec >= 0.0) ? initialPlaySec : actualStartSec;
    const double offsetSec = juce::jlimit(0.0, juce::jmax(0.0, clipDurSec - 0.02), targetAbs - actualStartSec);

    std::unique_ptr<juce::PositionableAudioSource> oldSource;
    {
        const juce::ScopedLock sl(previewLock);
        previewPlayingFlag.store(false, std::memory_order_release);
        transportSource.setSource(nullptr);
        oldSource = std::move(readerSource);
        readerSource = std::move(newSource);
        transportSource.setSource(readerSource.get(), 0, nullptr, sourceRate);
        transportSource.setPosition(offsetSec);
        transportSource.start();
        smoothedPreviewGain.setCurrentAndTargetValue(0.0f);
        smoothedPreviewGain.setTargetValue(previewGain.load(std::memory_order_relaxed));
        cachedPreviewPath = fullPath;
        cachedRangeStartSec = reqStart;
        cachedRangeEndSec = reqEnd;
        previewRangeStartSec.store(actualStartSec, std::memory_order_relaxed);
        previewDurationSec.store(clipDurSec, std::memory_order_relaxed);
        previewPositionSec.store(offsetSec, std::memory_order_relaxed);
        previewPlayingFlag.store(true, std::memory_order_release);
    }
    return true;  // oldSource is freed here, outside the lock the audio thread tries to take
}

bool SerumFinderAudioProcessor::seekPreview(double absoluteSec)
{
    if (isStandaloneCapture() && referenceCapture.busy())
        return false;
    const juce::ScopedLock sl(previewLock);
    if (readerSource == nullptr)
        return false;

    const double baseStart = previewRangeStartSec.load(std::memory_order_relaxed);
    const double clipDur = previewDurationSec.load(std::memory_order_relaxed);
    const double offsetSec = juce::jlimit(0.0, juce::jmax(0.0, clipDur - 0.02), absoluteSec - baseStart);
    transportSource.setPosition(offsetSec);
    transportSource.start();
    smoothedPreviewGain.setCurrentAndTargetValue(0.0f);
    smoothedPreviewGain.setTargetValue(previewGain.load(std::memory_order_relaxed));
    previewPositionSec.store(offsetSec, std::memory_order_relaxed);
    previewPlayingFlag.store(true, std::memory_order_release);
    return true;
}

void SerumFinderAudioProcessor::stopPreview(bool releaseSource)
{
    std::unique_ptr<juce::PositionableAudioSource> oldSource;
    {
        const juce::ScopedLock sl(previewLock);
        previewPlayingFlag.store(false, std::memory_order_release);
        previewPositionSec.store(0.0, std::memory_order_relaxed);
        if (releaseSource)
        {
            transportSource.setSource(nullptr);
            oldSource = std::move(readerSource);
            cachedPreviewPath.clear();
            cachedRangeStartSec = 0.0;
            cachedRangeEndSec = -1.0;
            previewRangeStartSec.store(0.0, std::memory_order_relaxed);
            previewDurationSec.store(0.0, std::memory_order_relaxed);
        }
    }
}

bool SerumFinderAudioProcessor::isPreviewPlaying() const
{
    return previewPlayingFlag.load(std::memory_order_acquire);
}

double SerumFinderAudioProcessor::getPreviewPositionSec() const
{
    return previewPositionSec.load(std::memory_order_relaxed);
}

double SerumFinderAudioProcessor::getPreviewAbsolutePositionSec() const
{
    return previewRangeStartSec.load(std::memory_order_relaxed)
           + previewPositionSec.load(std::memory_order_relaxed);
}

double SerumFinderAudioProcessor::getPreviewDurationSec() const
{
    return previewDurationSec.load(std::memory_order_relaxed);
}

void SerumFinderAudioProcessor::setPreviewGain(float gain)
{
    previewGain.store(juce::jlimit(0.0f, 1.0f, gain), std::memory_order_relaxed);
}

float SerumFinderAudioProcessor::getPreviewGain() const
{
    return previewGain.load(std::memory_order_relaxed);
}

juce::AudioProcessorEditor* SerumFinderAudioProcessor::createEditor()
{
    return new SerumFinderAudioProcessorEditor(*this);
}

void SerumFinderAudioProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    auto* root = new juce::DynamicObject();
    root->setProperty("version", 3);
    root->setProperty("previewGain", static_cast<double>(previewGain.load(std::memory_order_relaxed)));
    root->setProperty("midiMode", isMidiMode());
    root->setProperty("samplerRoot", getSamplerRoot());

    if (uiState != nullptr)
    {
        root->setProperty("includeSamples", uiState->includeSamples);
        root->setProperty("includePresets", uiState->includePresets);
        root->setProperty("excludeArps", uiState->excludeArps);
        root->setProperty("deepMatch", uiState->deepMatch);
        root->setProperty("topK", uiState->topK);
        root->setProperty("loadedSamplePath", uiState->loadedSampleFile.getFullPathName());
        root->setProperty("selectionStartSec", uiState->selectionStartSec);
        root->setProperty("selectionEndSec", uiState->selectionEndSec);
        root->setProperty("queryInfoText", uiState->queryInfoText);
        root->setProperty("queryInfoTone", static_cast<int>(uiState->queryInfoTone));

        juce::Array<juce::var> matchArr;
        for (const auto& m : uiState->matches)
        {
            auto* mo = new juce::DynamicObject();
            mo->setProperty("rank", m.rank);
            mo->setProperty("presetName", m.presetName);
            mo->setProperty("source", m.source);
            mo->setProperty("libraryName", m.libraryName);
            mo->setProperty("extension", m.extension);
            mo->setProperty("scorePct", m.scorePct);
            mo->setProperty("cosine", m.cosine);
            mo->setProperty("presetPath", m.path);
            mo->setProperty("previewWavPath", m.previewPath);
            mo->setProperty("previewRoot", m.previewRoot);
            mo->setProperty("alsoInText", m.alsoInText);
            mo->setProperty("duplicateCount", m.duplicateCount);
            matchArr.add(juce::var(mo));
        }
        root->setProperty("matches", matchArr);
    }

    auto jsonText = juce::JSON::toString(juce::var(root), true);
    destData.append(jsonText.toRawUTF8(), jsonText.getNumBytesAsUTF8());
}

void SerumFinderAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    if (data == nullptr || sizeInBytes <= 0)
        return;

    // Backwards compatibility with v1 state (raw 4-byte float previewGain)
    if (sizeInBytes == sizeof(float))
    {
        float g = 0.80f;
        std::memcpy(&g, data, sizeof(float));
        if (std::isfinite(g))
            setPreviewGain(g);
        return;
    }

    auto text = juce::String::fromUTF8(static_cast<const char*>(data), sizeInBytes);
    auto parsed = juce::JSON::parse(text);
    auto* root = parsed.getDynamicObject();
    if (root == nullptr)
        return;

    if (root->hasProperty("previewGain"))
    {
        const float g = static_cast<float>(static_cast<double>(root->getProperty("previewGain")));
        if (std::isfinite(g))
            setPreviewGain(g);
    }

    setMidiMode(root->hasProperty("midiMode") && static_cast<bool>(root->getProperty("midiMode")));
    if (root->hasProperty("samplerRoot"))
        setSamplerRoot(static_cast<int>(root->getProperty("samplerRoot")));

    if (uiState == nullptr)
        return;

    uiState->includeSamples = !root->hasProperty("includeSamples") || static_cast<bool>(root->getProperty("includeSamples"));
    uiState->includePresets = !root->hasProperty("includePresets") || static_cast<bool>(root->getProperty("includePresets"));
    uiState->deepMatch = root->hasProperty("deepMatch") && static_cast<bool>(root->getProperty("deepMatch"));
    if (root->hasProperty("excludeArps"))
        uiState->excludeArps = static_cast<bool>(root->getProperty("excludeArps"));
    if (root->hasProperty("topK"))
        uiState->topK = juce::jlimit(1, 20, static_cast<int>(root->getProperty("topK")));

    uiState->loadedWaveformPeaks.clear();
    uiState->loadedSampleDurationSec = 0.0;
    uiState->selectionStartSec = 0.0;
    uiState->selectionEndSec = 0.0;
    uiState->loadedSampleError.clear();
    uiState->loadedSamplePlayable = false;
    uiState->loadedSampleValid = false;
    uiState->loadedSampleFile = juce::File();

    const auto samplePath = root->getProperty("loadedSamplePath").toString();
    if (samplePath.isNotEmpty())
    {
        juce::File f(samplePath);
        if (f.existsAsFile())
        {
            uiState->loadedSampleFile = f;
            uiState->loadedSampleValid = f.getSize() > 0;
        }
    }

    if (root->hasProperty("selectionStartSec"))
    {
        const double s = static_cast<double>(root->getProperty("selectionStartSec"));
        if (std::isfinite(s) && s >= 0.0)
            uiState->selectionStartSec = s;
    }
    if (root->hasProperty("selectionEndSec"))
    {
        const double e = static_cast<double>(root->getProperty("selectionEndSec"));
        if (std::isfinite(e) && e >= 0.0)
            uiState->selectionEndSec = e;
    }

    ++uiState->searchGeneration;
    uiState->isSearching = false;
    uiState->resultsRequest = {};
    uiState->deferredSearch.reset();
    uiState->matches.clear();
    if (auto* arr = root->getProperty("matches").getArray())
    {
        for (const auto& item : *arr)
        {
            if (auto* mo = item.getDynamicObject())
            {
                SearchMatch m;
                m.rank = static_cast<int>(mo->getProperty("rank"));
                m.presetName = mo->getProperty("presetName").toString();
                // Serum 1 results cached in v2 sessions are not part of this library.
                if (mo->getProperty("synth").toString() == "serum1")
                    continue;
                if (mo->getProperty("source").toString() == "sample")
                    m.source = "sample";
                m.libraryName = mo->getProperty("libraryName").toString();
                m.extension = mo->getProperty("extension").toString();
                m.scorePct = static_cast<double>(mo->getProperty("scorePct"));
                m.cosine = static_cast<double>(mo->getProperty("cosine"));
                m.path = mo->getProperty("presetPath").toString();
                m.previewPath = mo->getProperty("previewWavPath").toString();
                if (mo->hasProperty("previewRoot"))
                    m.previewRoot = static_cast<int>(mo->getProperty("previewRoot"));
                m.alsoInText = mo->getProperty("alsoInText").toString();
                m.duplicateCount = static_cast<int>(mo->getProperty("duplicateCount"));
                if (m.isSample() ? uiState->includeSamples : uiState->includePresets)
                    uiState->matches.add(m);
            }
        }
    }

    if (root->hasProperty("queryInfoText"))
    {
        auto qtxt = root->getProperty("queryInfoText").toString();
        if (qtxt.isNotEmpty())
            uiState->queryInfoText = qtxt;
    }
    if (root->hasProperty("queryInfoTone"))
    {
        const int tone = juce::jlimit(0, 3, static_cast<int>(root->getProperty("queryInfoTone")));
        uiState->queryInfoTone = static_cast<UiState::InfoTone>(tone);
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
#ifdef SF_HAS_CLAP
    return new SerumFinderAudioProcessor(clap_juce_extensions::clap_properties{}.is_clap);
#else
    return new SerumFinderAudioProcessor();
#endif
}
