#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <cmath>

// Instrument: stereo out only. Capture effect: input = output, audio passes through.
juce::AudioProcessor::BusesProperties SerumFinderAudioProcessor::makeBusesProperties()
{
    if (isCapturePlugin)
        return BusesProperties()
            .withInput("Input", juce::AudioChannelSet::stereo(), true)
            .withOutput("Output", juce::AudioChannelSet::stereo(), true);
    return BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true);
}

SerumFinderAudioProcessor::SerumFinderAudioProcessor()
    : AudioProcessor(makeBusesProperties())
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
    const int preparedBlockSize = juce::jmax(1024, samplesPerBlock);
    const juce::ScopedLock sl(previewLock);
    previewMixBuffer.setSize(2, preparedBlockSize, false, true, true);
    smoothedPreviewGain.reset(currentSampleRate, 0.008);
    smoothedPreviewGain.setCurrentAndTargetValue(previewGain.load(std::memory_order_relaxed));
    transportSource.prepareToPlay(preparedBlockSize, currentSampleRate);

    if (isCapturePlugin)
        prepareCaptureBuffer(currentSampleRate, getTotalNumInputChannels());
}

void SerumFinderAudioProcessor::prepareCaptureBuffer(double sampleRate, int numInputChannels)
{
    const int capacity = static_cast<int>(std::ceil(sampleRate * kCaptureMaxSeconds));
    const int channels = juce::jlimit(1, 2, numInputChannels);
    const juce::ScopedLock sl(captureAllocLock);
    // Hosts call prepareToPlay again on many occasions (transport start, buffer size change).
    // Keep the recording unless the format really changed.
    if (capacity == captureCapacity && channels == captureChannels.load(std::memory_order_relaxed)
        && std::abs(sampleRate - captureSampleRate) < 1e-6)
        return;
    captureRecording.store(false, std::memory_order_release);
    captureBuffer.setSize(channels, juce::jmax(1, capacity), false, true, false);
    captureBuffer.clear();
    capturePeakBucket = juce::jmax(1, juce::roundToInt(sampleRate / kCapturePeaksPerSecond));
    capturePeaks.assign(static_cast<size_t>(capacity / capturePeakBucket + 2), 0.0f);
    captureCapacity = capacity;
    captureSampleRate = sampleRate;
    captureChannels.store(channels, std::memory_order_relaxed);
    captureWritten.store(0, std::memory_order_release);
    capturePeakCount.store(0, std::memory_order_release);
}

// Audio thread: no locks, no allocations. Only prepareToPlay changes the buffer, and hosts never
// call it while processBlock runs.
void SerumFinderAudioProcessor::writeCapture(const juce::AudioBuffer<float>& buffer, int numInputChannels)
{
    if (!captureRecording.load(std::memory_order_acquire) || capturePaused.load(std::memory_order_relaxed))
        return;
    const int capacity = captureCapacity;
    const int written = captureWritten.load(std::memory_order_acquire);
    const int n = juce::jmin(buffer.getNumSamples(), capacity - written);
    const int channels = juce::jmin(captureChannels.load(std::memory_order_relaxed), captureBuffer.getNumChannels());
    if (n > 0 && channels > 0)
    {
        for (int c = 0; c < channels; ++c)
        {
            auto* dst = captureBuffer.getWritePointer(c) + written;
            if (numInputChannels <= 0)
                juce::FloatVectorOperations::clear(dst, n);
            else
                juce::FloatVectorOperations::copy(dst, buffer.getReadPointer(juce::jmin(c, numInputChannels - 1)), n);
        }

        // Live waveform: one peak per capturePeakBucket samples, absolute positions, so a
        // restart (captureWritten back to 0) needs no extra state here.
        const int bucket = capturePeakBucket;
        const int maxPeaks = static_cast<int>(capturePeaks.size());
        for (int pos = written; pos < written + n;)
        {
            const int idx = pos / bucket;
            const int segEnd = juce::jmin(written + n, (idx + 1) * bucket);
            float peak = 0.0f;
            for (int c = 0; c < channels; ++c)
            {
                const auto range = juce::FloatVectorOperations::findMinAndMax(
                    captureBuffer.getReadPointer(c) + pos, segEnd - pos);
                peak = juce::jmax(peak, std::abs(range.getStart()), std::abs(range.getEnd()));
            }
            if (idx < maxPeaks)
                capturePeaks[static_cast<size_t>(idx)] = (pos % bucket == 0) ? peak
                                                                             : juce::jmax(capturePeaks[static_cast<size_t>(idx)], peak);
            pos = segEnd;
        }

        int expected = written;
        if (!captureWritten.compare_exchange_strong(expected, written + n, std::memory_order_acq_rel))
            return;  // Record was pressed again while this block was written: drop the block
        capturePeakCount.store((written + n) / bucket, std::memory_order_release);
    }
    if (written + n >= capacity)
    {
        captureRecording.store(false, std::memory_order_release);
        captureStoppedByItself.store(true, std::memory_order_release);
    }
}

bool SerumFinderAudioProcessor::startCaptureRecording()
{
    const juce::ScopedLock sl(captureAllocLock);
    if (!isCapturePlugin || captureCapacity <= 0)
        return false;
    captureRecording.store(false, std::memory_order_release);
    captureStoppedByItself.store(false, std::memory_order_relaxed);
    capturePaused.store(false, std::memory_order_relaxed);
    captureWritten.store(0, std::memory_order_release);
    capturePeakCount.store(0, std::memory_order_release);
    captureRecording.store(true, std::memory_order_release);
    return true;
}

void SerumFinderAudioProcessor::stopCaptureRecording()
{
    captureRecording.store(false, std::memory_order_release);
}

bool SerumFinderAudioProcessor::isCaptureRecording() const
{
    return captureRecording.load(std::memory_order_acquire);
}

void SerumFinderAudioProcessor::setCapturePaused(bool shouldPause)
{
    capturePaused.store(shouldPause, std::memory_order_relaxed);
}

bool SerumFinderAudioProcessor::isCapturePaused() const
{
    return capturePaused.load(std::memory_order_relaxed);
}

bool SerumFinderAudioProcessor::takeCaptureStoppedByItself()
{
    return captureStoppedByItself.exchange(false, std::memory_order_acq_rel);
}

double SerumFinderAudioProcessor::getCaptureRecordedSeconds() const
{
    const double rate = captureSampleRate;
    return rate > 0.0 ? captureWritten.load(std::memory_order_acquire) / rate : 0.0;
}

void SerumFinderAudioProcessor::appendCapturePeaks(std::vector<float>& out) const
{
    const juce::ScopedLock sl(captureAllocLock);
    const int count = juce::jmin(capturePeakCount.load(std::memory_order_acquire), static_cast<int>(capturePeaks.size()));
    if (static_cast<int>(out.size()) > count)
        out.clear();  // a new recording started
    for (int i = static_cast<int>(out.size()); i < count; ++i)
        out.push_back(capturePeaks[static_cast<size_t>(i)]);
}

bool SerumFinderAudioProcessor::copyCapturedAudio(juce::AudioBuffer<float>& out, double& outSampleRate) const
{
    const juce::ScopedLock sl(captureAllocLock);
    const int channels = juce::jmin(captureChannels.load(std::memory_order_relaxed), captureBuffer.getNumChannels());
    const int frames = juce::jmin(captureWritten.load(std::memory_order_acquire), captureCapacity);
    if (!isCapturePlugin || channels <= 0 || frames <= 0 || captureSampleRate <= 0.0)
        return false;
    out.setSize(channels, frames, false, false, false);
    for (int c = 0; c < channels; ++c)
        out.copyFrom(c, 0, captureBuffer, c, 0, frames);
    outSampleRate = captureSampleRate;
    return true;
}

void SerumFinderAudioProcessor::releaseResources()
{
    const juce::ScopedLock sl(previewLock);
    transportSource.releaseResources();
}

bool SerumFinderAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto out = layouts.getMainOutputChannelSet();
    if (!isCapturePlugin)
        return out == juce::AudioChannelSet::stereo();
    // Capture: mono or stereo, input = output (a pass-through insert)
    if (out != juce::AudioChannelSet::mono() && out != juce::AudioChannelSet::stereo())
        return false;
    return layouts.getMainInputChannelSet() == out;
}

void SerumFinderAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    const int numChannels = buffer.getNumChannels();

    if (isCapturePlugin)
    {
        // Pass-through, no latency: record what came in, before the preview is mixed in, so
        // previews never end up in a capture.
        const int numIn = juce::jmin(getTotalNumInputChannels(), numChannels);
        for (int ch = numIn; ch < numChannels; ++ch)
            buffer.clear(ch, 0, numSamples);
        writeCapture(buffer, numIn);
    }
    else
    {
        buffer.clear();
    }

    // Mix preview playback non-blockingly into the output (mono: both preview channels summed)
    const juce::ScopedTryLock tryLock(previewLock);
    if (tryLock.isLocked())
    {
        if (previewPlayingFlag.load(std::memory_order_acquire) && transportSource.isPlaying() && numChannels >= 1)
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
                if (numChannels >= 2)
                {
                    for (int ch = 0; ch < 2; ++ch)
                        buffer.addFrom(ch, start, previewMixBuffer, ch, 0, n, 1.0f);
                }
                else
                {
                    buffer.addFrom(0, start, previewMixBuffer, 0, 0, n, 0.5f);
                    buffer.addFrom(0, start, previewMixBuffer, 1, 0, n, 0.5f);
                }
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

bool SerumFinderAudioProcessor::playPreviewFile(const juce::File& wavFile, double startSec, double endSec, double initialPlaySec)
{
    if (!wavFile.existsAsFile())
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
    root->setProperty("version", 2);
    root->setProperty("previewGain", static_cast<double>(previewGain.load(std::memory_order_relaxed)));

    if (uiState != nullptr)
    {
        root->setProperty("synthFilterId", uiState->synthFilterId);
        root->setProperty("excludeArps", uiState->excludeArps);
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
            mo->setProperty("synth", m.synth);
            mo->setProperty("libraryName", m.libraryName);
            mo->setProperty("extension", m.extension);
            mo->setProperty("scorePct", m.scorePct);
            mo->setProperty("cosine", m.cosine);
            mo->setProperty("presetPath", m.presetPath);
            mo->setProperty("previewWavPath", m.previewWavPath);
            mo->setProperty("previewMidPath", m.previewMidPath);
            mo->setProperty("previewLowPath", m.previewLowPath);
            mo->setProperty("recommendedLow", m.recommendedLow);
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
                m.previewMidPath = mo->getProperty("previewMidPath").toString();
                m.previewLowPath = mo->getProperty("previewLowPath").toString();
                m.recommendedLow = static_cast<bool>(mo->getProperty("recommendedLow"));
                if (m.previewMidPath.isEmpty() && m.previewLowPath.isEmpty())
                    m.previewMidPath = m.previewWavPath;  // state saved by an older build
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
