#include "PluginProcessor.h"
#include "PluginEditor.h"

SerumFinderAudioProcessor::SerumFinderAudioProcessor()
    : AudioProcessor(BusesProperties()
#if !JucePlugin_IsSynth
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
#endif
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
    const int maxCaptureSamples = static_cast<int>(currentSampleRate * 4.0);
    captureBuffer.setSize(2, maxCaptureSamples, false, true, true);
    captureWritePos.store(0);
    captureState.store(static_cast<int>(CaptureState::Idle));

    const juce::ScopedLock sl(previewLock);
    previewMixBuffer.setSize(2, juce::jmax(1024, samplesPerBlock), false, true, true);
    smoothedPreviewGain.reset(currentSampleRate, 0.02);
    smoothedPreviewGain.setCurrentAndTargetValue(previewGain.load(std::memory_order_relaxed));
    transportSource.prepareToPlay(samplesPerBlock, currentSampleRate);
}

void SerumFinderAudioProcessor::releaseResources()
{
    const juce::ScopedLock sl(previewLock);
    transportSource.releaseResources();
}

bool SerumFinderAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto& mainOut = layouts.getMainOutputChannelSet();
    if (mainOut != juce::AudioChannelSet::stereo())
        return false;
#if JucePlugin_IsSynth
    return true;
#else
    const auto& mainIn = layouts.getMainInputChannelSet();
    return mainIn == juce::AudioChannelSet::stereo() || mainIn == juce::AudioChannelSet::mono() || mainIn.isDisabled();
#endif
}

void SerumFinderAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    const int numChannels = buffer.getNumChannels();

#if JucePlugin_IsSynth
    buffer.clear();
#else
    // 1. Capture incoming DAW audio if active (zero-allocation, lock-free)
    if (captureState.load(std::memory_order_acquire) == static_cast<int>(CaptureState::Capturing))
    {
        int pos = captureWritePos.load(std::memory_order_relaxed);
        const int remaining = captureTargetSamples - pos;
        const int toCopy = juce::jmin(numSamples, remaining);
        if (toCopy > 0 && numChannels > 0)
        {
            const float* srcL = buffer.getReadPointer(0);
            const float* srcR = numChannels > 1 ? buffer.getReadPointer(1) : srcL;
            captureBuffer.copyFrom(0, pos, srcL, toCopy);
            captureBuffer.copyFrom(1, pos, srcR, toCopy);
            pos += toCopy;
            captureWritePos.store(pos, std::memory_order_relaxed);
        }
        if (pos >= captureTargetSamples)
            captureState.store(static_cast<int>(CaptureState::Ready), std::memory_order_release);
    }
#endif

    // 2. Mix preview playback non-blockingly into stereo output
    const juce::ScopedTryLock tryLock(previewLock);
    if (tryLock.isLocked())
    {
        if (transportSource.isPlaying() && numChannels >= 2)
        {
            if (previewMixBuffer.getNumSamples() < numSamples)
                return;
            previewMixBuffer.clear();
            juce::AudioSourceChannelInfo info(&previewMixBuffer, 0, numSamples);
            transportSource.getNextAudioBlock(info);

            smoothedPreviewGain.setTargetValue(previewGain.load(std::memory_order_relaxed));
            smoothedPreviewGain.applyGain(previewMixBuffer, numSamples);

            for (int ch = 0; ch < 2; ++ch)
                buffer.addFrom(ch, 0, previewMixBuffer, ch, 0, numSamples, 1.0f);

            if (transportSource.hasStreamFinished() || !transportSource.isPlaying())
                previewPlayingFlag.store(false, std::memory_order_release);
        }
        else if (previewPlayingFlag.load(std::memory_order_relaxed))
        {
            previewPlayingFlag.store(false, std::memory_order_release);
        }
    }
}

void SerumFinderAudioProcessor::startTrackCapture(double seconds)
{
    captureTargetSamples = juce::jlimit(1024, captureBuffer.getNumSamples(),
                                        static_cast<int>(currentSampleRate * seconds));
    captureWritePos.store(0, std::memory_order_relaxed);
    captureState.store(static_cast<int>(CaptureState::Capturing), std::memory_order_release);
}

float SerumFinderAudioProcessor::getCaptureProgress() const
{
    if (captureTargetSamples <= 0)
        return 0.0f;
    return juce::jlimit(0.0f, 1.0f, static_cast<float>(captureWritePos.load()) / static_cast<float>(captureTargetSamples));
}

bool SerumFinderAudioProcessor::consumeCapturedAudioToWav(const juce::File& targetWav)
{
    if (captureState.load(std::memory_order_acquire) != static_cast<int>(CaptureState::Ready))
        return false;

    const int nSamples = captureTargetSamples;
    juce::WavAudioFormat wav;
    targetWav.deleteFile();
    std::unique_ptr<juce::FileOutputStream> outStream(targetWav.createOutputStream());
    if (outStream == nullptr)
    {
        captureState.store(static_cast<int>(CaptureState::Idle), std::memory_order_release);
        return false;
    }

    std::unique_ptr<juce::AudioFormatWriter> writer(
        wav.createWriterFor(outStream.get(), currentSampleRate, 2, 16, {}, 0));
    if (writer == nullptr)
    {
        captureState.store(static_cast<int>(CaptureState::Idle), std::memory_order_release);
        return false;
    }
    outStream.release();
    writer->writeFromAudioSampleBuffer(captureBuffer, 0, nSamples);
    writer.reset();

    captureState.store(static_cast<int>(CaptureState::Idle), std::memory_order_release);
    return true;
}

bool SerumFinderAudioProcessor::playPreviewFile(const juce::File& wavFile)
{
    if (!wavFile.existsAsFile())
        return false;

    auto* reader = formatManager.createReaderFor(wavFile);
    if (reader == nullptr)
        return false;

    auto newSource = std::make_unique<juce::AudioFormatReaderSource>(reader, true);

    const juce::ScopedLock sl(previewLock);
    transportSource.stop();
    transportSource.setSource(nullptr);
    readerSource = std::move(newSource);
    transportSource.setSource(readerSource.get(), 0, nullptr, reader->sampleRate);
    transportSource.setPosition(0.0);
    transportSource.start();
    previewPlayingFlag.store(true, std::memory_order_release);
    return true;
}

void SerumFinderAudioProcessor::stopPreview()
{
    const juce::ScopedLock sl(previewLock);
    transportSource.stop();
    transportSource.setSource(nullptr);
    readerSource.reset();
    previewPlayingFlag.store(false, std::memory_order_release);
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
    const float g = previewGain.load(std::memory_order_relaxed);
    destData.append(&g, sizeof(float));
}

void SerumFinderAudioProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    if (data != nullptr && sizeInBytes == sizeof(float))
    {
        float g = 0.80f;
        std::memcpy(&g, data, sizeof(float));
        if (std::isfinite(g))
            setPreviewGain(g);
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new SerumFinderAudioProcessor();
}
