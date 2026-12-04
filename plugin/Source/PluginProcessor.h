#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <memory>
#include <vector>
#include "BackendClient.h"

class SerumFinderAudioProcessor : public juce::AudioProcessor
{
public:
    struct UiState
    {
        enum class InfoTone { Muted = 0, Success, Warning, Danger };

        int activeTab { 0 };
        int synthFilterId { 1 };
        bool excludeArps { true };
        int topK { 7 };
        int editorWidth { 820 };
        int editorHeight { 580 };

        juce::File loadedSampleFile;
        double loadedSampleDurationSec { 0.0 };
        bool loadedSampleValid { false };
        bool loadedSamplePlayable { false };
        juce::String loadedSampleError;
        std::vector<float> loadedWaveformPeaks;

        juce::Array<SearchMatch> matches;
        bool isSearching { false };
        juce::uint64 searchGeneration { 0 };
        juce::String queryInfoText { "Drop any sample (<= 20s) from Explorer or your DAW browser." };
        InfoTone queryInfoTone { InfoTone::Muted };

        juce::String currentlyPlayingPath;
        juce::String statusText { "Connecting to backend..." };
        InfoTone statusTone { InfoTone::Muted };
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
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    // Direct preview playback inside DAW
    bool playPreviewFile(const juce::File& wavFile);
    void stopPreview();
    bool isPreviewPlaying() const;
    void setPreviewGain(float gain);
    float getPreviewGain() const;

    // UI/search state persists across DAW editor close/reopen (e.g. switching to Serum in FL Studio)
    std::shared_ptr<UiState> getUiState() const { return uiState; }

private:
    double currentSampleRate { 48000.0 };

    // Preview playback
    juce::CriticalSection previewLock;
    juce::AudioFormatManager formatManager;
    // Whole preview decoded into memory on the message thread: no disk reads on the audio thread
    std::unique_ptr<juce::PositionableAudioSource> readerSource;
    juce::AudioTransportSource transportSource;
    juce::AudioBuffer<float> previewMixBuffer;
    std::atomic<bool> previewPlayingFlag { false };
    std::atomic<float> previewGain { 0.80f };
    juce::SmoothedValue<float> smoothedPreviewGain;
    std::shared_ptr<UiState> uiState { std::make_shared<UiState>() };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SerumFinderAudioProcessor)
};
