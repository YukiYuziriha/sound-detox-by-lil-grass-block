#pragma once

#include <JuceHeader.h>
#include <atomic>

class SerumFinderAudioProcessor : public juce::AudioProcessor
{
public:
    enum class CaptureState
    {
        Idle = 0,
        Capturing = 1,
        Ready = 2
    };

    SerumFinderAudioProcessor();
    ~SerumFinderAudioProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override
    {
#if JucePlugin_IsSynth
        return true;
#else
        return false;
#endif
    }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    bool supportsTrackCapture() const
    {
#if JucePlugin_IsSynth
        return false;
#else
        return true;
#endif
    }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    // Live track audio capture (up to 3.0s)
    void startTrackCapture(double seconds = 3.0);
    CaptureState getCaptureState() const { return static_cast<CaptureState>(captureState.load()); }
    float getCaptureProgress() const;
    bool consumeCapturedAudioToWav(const juce::File& targetWav);

    // Direct preview playback inside DAW
    bool playPreviewFile(const juce::File& wavFile);
    void stopPreview();
    bool isPreviewPlaying() const;
    void setPreviewGain(float gain);
    float getPreviewGain() const;

private:
    double currentSampleRate { 48000.0 };

    // Capture buffer (written only on audio thread when Capturing, read only when Ready)
    juce::AudioBuffer<float> captureBuffer;
    int captureTargetSamples { 0 };
    std::atomic<int> captureWritePos { 0 };
    std::atomic<int> captureState { static_cast<int>(CaptureState::Idle) };

    // Preview playback
    juce::CriticalSection previewLock;
    juce::AudioFormatManager formatManager;
    std::unique_ptr<juce::AudioFormatReaderSource> readerSource;
    juce::AudioTransportSource transportSource;
    juce::AudioBuffer<float> previewMixBuffer;
    std::atomic<bool> previewPlayingFlag { false };
    std::atomic<float> previewGain { 0.80f };
    juce::SmoothedValue<float> smoothedPreviewGain;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SerumFinderAudioProcessor)
};
