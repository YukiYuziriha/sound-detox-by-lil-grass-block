#include "PluginProcessor.h"
#include "PluginEditor.h"

SerumFinderAudioProcessor::SerumFinderAudioProcessor()
    : AudioProcessor(BusesProperties()
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true))
{
    formatManager.registerBasicFormats();
}

SerumFinderAudioProcessor::~SerumFinderAudioProcessor()
{
    stopPreview();
}

void SerumFinderAudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate > 0.0 ? sampleRate : 48000.0;
    const int preparedBlockSize = juce::jmax(1024, samplesPerBlock);
    const juce::ScopedLock sl(previewLock);
    previewMixBuffer.setSize(2, preparedBlockSize, false, true, true);
    smoothedPreviewGain.reset(currentSampleRate, 0.02);
    smoothedPreviewGain.setCurrentAndTargetValue(previewGain.load(std::memory_order_relaxed));
    transportSource.prepareToPlay(preparedBlockSize, currentSampleRate);
}

void SerumFinderAudioProcessor::releaseResources()
{
    const juce::ScopedLock sl(previewLock);
    transportSource.releaseResources();
}

bool SerumFinderAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    return layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
}

void SerumFinderAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    const int numChannels = buffer.getNumChannels();

    buffer.clear();

    // Mix preview playback non-blockingly into stereo output
    const juce::ScopedTryLock tryLock(previewLock);
    if (tryLock.isLocked())
    {
        if (transportSource.isPlaying() && numChannels >= 2)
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
                for (int ch = 0; ch < 2; ++ch)
                    buffer.addFrom(ch, start, previewMixBuffer, ch, 0, n, 1.0f);
            }

            if (transportSource.hasStreamFinished() || !transportSource.isPlaying())
                previewPlayingFlag.store(false, std::memory_order_release);
        }
        else if (previewPlayingFlag.load(std::memory_order_relaxed))
        {
            previewPlayingFlag.store(false, std::memory_order_release);
        }
    }
}

bool SerumFinderAudioProcessor::playPreviewFile(const juce::File& wavFile)
{
    if (!wavFile.existsAsFile())
        return false;

    std::unique_ptr<juce::AudioFormatReader> reader(formatManager.createReaderFor(wavFile));
    if (reader == nullptr)
        return false;

    // Previews are a few seconds long: decode them fully here so processBlock never touches disk
    constexpr juce::int64 maxPreviewSamples = 48000 * 60;
    const int len = (int) juce::jmin(reader->lengthInSamples, maxPreviewSamples);
    if (len <= 0)
        return false;
    juce::AudioBuffer<float> data(2, len);
    data.clear();
    reader->read(&data, 0, len, 0, true, true);
    const double sourceRate = reader->sampleRate;
    auto newSource = std::make_unique<juce::MemoryAudioSource>(data, true, false);

    std::unique_ptr<juce::PositionableAudioSource> oldSource;
    {
        const juce::ScopedLock sl(previewLock);
        transportSource.stop();
        transportSource.setSource(nullptr);
        oldSource = std::move(readerSource);
        readerSource = std::move(newSource);
        transportSource.setSource(readerSource.get(), 0, nullptr, sourceRate);
        transportSource.setPosition(0.0);
        transportSource.start();
        previewPlayingFlag.store(true, std::memory_order_release);
    }
    return true;  // oldSource is freed here, outside the lock the audio thread tries to take
}

void SerumFinderAudioProcessor::stopPreview()
{
    std::unique_ptr<juce::PositionableAudioSource> oldSource;
    {
        const juce::ScopedLock sl(previewLock);
        transportSource.stop();
        transportSource.setSource(nullptr);
        oldSource = std::move(readerSource);
        previewPlayingFlag.store(false, std::memory_order_release);
    }
}

bool SerumFinderAudioProcessor::isPreviewPlaying() const
{
    return previewPlayingFlag.load(std::memory_order_acquire);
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
    root->setProperty("version", 2);
    root->setProperty("previewGain", static_cast<double>(previewGain.load(std::memory_order_relaxed)));

    if (uiState != nullptr)
    {
        root->setProperty("synthFilterId", uiState->synthFilterId);
        root->setProperty("excludeArps", uiState->excludeArps);
        root->setProperty("topK", uiState->topK);
        root->setProperty("loadedSamplePath", uiState->loadedSampleFile.getFullPathName());
        root->setProperty("queryInfoText", uiState->queryInfoText);
        root->setProperty("queryInfoTone", static_cast<int>(uiState->queryInfoTone));

        juce::Array<juce::var> matchArr;
        for (const auto& m : uiState->matches)
        {
            auto* mo = new juce::DynamicObject();
            mo->setProperty("rank", m.rank);
            mo->setProperty("presetName", m.presetName);
            mo->setProperty("synth", m.synth);
            mo->setProperty("libraryName", m.libraryName);
            mo->setProperty("extension", m.extension);
            mo->setProperty("scorePct", m.scorePct);
            mo->setProperty("cosine", m.cosine);
            mo->setProperty("presetPath", m.presetPath);
            mo->setProperty("previewWavPath", m.previewWavPath);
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

    if (uiState == nullptr)
        return;

    if (root->hasProperty("synthFilterId"))
        uiState->synthFilterId = juce::jlimit(1, 3, static_cast<int>(root->getProperty("synthFilterId")));
    if (root->hasProperty("excludeArps"))
        uiState->excludeArps = static_cast<bool>(root->getProperty("excludeArps"));
    if (root->hasProperty("topK"))
        uiState->topK = juce::jlimit(1, 20, static_cast<int>(root->getProperty("topK")));

    uiState->loadedWaveformPeaks.clear();
    uiState->loadedSampleDurationSec = 0.0;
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
                m.synth = mo->getProperty("synth").toString();
                m.libraryName = mo->getProperty("libraryName").toString();
                m.extension = mo->getProperty("extension").toString();
                m.scorePct = static_cast<double>(mo->getProperty("scorePct"));
                m.cosine = static_cast<double>(mo->getProperty("cosine"));
                m.presetPath = mo->getProperty("presetPath").toString();
                m.previewWavPath = mo->getProperty("previewWavPath").toString();
                m.alsoInText = mo->getProperty("alsoInText").toString();
                m.duplicateCount = static_cast<int>(mo->getProperty("duplicateCount"));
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
    return new SerumFinderAudioProcessor();
}
