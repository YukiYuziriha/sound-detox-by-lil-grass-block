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
