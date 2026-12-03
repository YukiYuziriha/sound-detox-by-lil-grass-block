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
