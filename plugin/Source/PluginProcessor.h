#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <memory>
#include <vector>
#include "BackendClient.h"

// 1 in "Serum Finder Capture" (audio effect for a mixer insert / the master bus), 0 in the
// "Serum Finder" instrument and desktop app. Set per target in plugin/CMakeLists.txt.
#ifndef SF_CAPTURE_PLUGIN
#define SF_CAPTURE_PLUGIN 0
#endif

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
        int editorWidth { 860 };  // room for the header status next to the About (i) button
        int editorHeight { 580 };

        juce::File loadedSampleFile;
        double loadedSampleDurationSec { 0.0 };
        double selectionStartSec { 0.0 };
        double selectionEndSec { 0.0 };
        bool loadedSampleValid { false };
        bool loadedSamplePlayable { false };
        juce::String loadedSampleError;
        std::vector<float> loadedWaveformPeaks;

        juce::Array<SearchMatch> matches;
        bool isSearching { false };
        juce::uint64 searchGeneration { 0 };
        juce::String queryInfoText { defaultQueryInfoText() };
        InfoTone queryInfoTone { InfoTone::Muted };

        juce::String currentlyPlayingPath;
        juce::String statusText { "Connecting to backend..." };
        InfoTone statusTone { InfoTone::Muted };
    };

    static constexpr bool isCapturePlugin = (SF_CAPTURE_PLUGIN != 0);
    static constexpr double kCaptureMaxSeconds = 60.0;   // a recording stops by itself here
    static constexpr int kCapturePeaksPerSecond = 100;     // live waveform resolution

    static juce::String defaultQueryInfoText()
    {
        if (isCapturePlugin)
            return "Press Record, play your track, then press Stop. Or drop any sample here.";
#if JUCE_MAC
        return "Drop any sample from Finder or your DAW browser.";
#else
        return "Drop any sample from Explorer or your DAW browser.";
#endif
    }

    SerumFinderAudioProcessor();
    ~SerumFinderAudioProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return !isCapturePlugin; }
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
    bool playPreviewFile(const juce::File& wavFile, double startSec = 0.0, double endSec = -1.0, double initialPlaySec = -1.0);
    bool seekPreview(double absoluteSec);
    void stopPreview(bool releaseSource = false);
    bool isPreviewPlaying() const;
    double getPreviewPositionSec() const;
    double getPreviewAbsolutePositionSec() const;
    double getPreviewDurationSec() const;
    void setPreviewGain(float gain);
    float getPreviewGain() const;

    // Capture plugin: records what passes through the insert between Record and Stop (up to
    // kCaptureMaxSeconds). All message thread. Recording continues while the editor is closed.
    bool startCaptureRecording();        // false: the host has not prepared audio yet
    void stopCaptureRecording();
    bool isCaptureRecording() const;
    void setCapturePaused(bool shouldPause);  // paused: audio passes through but is not recorded
    bool isCapturePaused() const;
    bool takeCaptureStoppedByItself();   // true once after the max length was reached
    double getCaptureRecordedSeconds() const;
    // Appends the live waveform peaks (0..1, kCapturePeaksPerSecond per second) from index
    // out.size() on, so the caller can poll with the same vector.
    void appendCapturePeaks(std::vector<float>& out) const;
    // Copies the recorded audio (1 or 2 channels). False when nothing was recorded.
    bool copyCapturedAudio(juce::AudioBuffer<float>& out, double& outSampleRate) const;

    // UI/search state persists across DAW editor close/reopen (e.g. switching to Serum in FL Studio)
    std::shared_ptr<UiState> getUiState() const { return uiState; }

private:
    static BusesProperties makeBusesProperties();

    double currentSampleRate { 48000.0 };

    // Preview playback
    juce::CriticalSection previewLock;
    juce::AudioFormatManager formatManager;
    // Whole preview decoded into memory on the message thread: no disk reads on the audio thread
    std::unique_ptr<juce::PositionableAudioSource> readerSource;
    juce::AudioTransportSource transportSource;
    juce::AudioBuffer<float> previewMixBuffer;
    juce::String cachedPreviewPath;
    double cachedRangeStartSec { 0.0 };
    double cachedRangeEndSec { -1.0 };
    std::atomic<bool> previewPlayingFlag { false };
    std::atomic<double> previewRangeStartSec { 0.0 };
    std::atomic<double> previewPositionSec { 0.0 };
    std::atomic<double> previewDurationSec { 0.0 };
    std::atomic<float> previewGain { 0.80f };
    juce::SmoothedValue<float> smoothedPreviewGain;
    std::shared_ptr<UiState> uiState { std::make_shared<UiState>() };

    // Capture recording buffer (capture plugin only), sized in prepareToPlay. processBlock writes
    // it without locks or allocations while captureRecording is set and publishes captureWritten
    // (frames recorded) and capturePeakCount. captureAllocLock is taken only by prepareToPlay and
    // the message-thread calls above, never by processBlock.
    void prepareCaptureBuffer(double sampleRate, int numInputChannels);
    void writeCapture(const juce::AudioBuffer<float>& buffer, int numInputChannels);
    juce::CriticalSection captureAllocLock;
    juce::AudioBuffer<float> captureBuffer;
    std::vector<float> capturePeaks;
    int captureCapacity { 0 };
    int capturePeakBucket { 1 };  // samples per live waveform peak
    double captureSampleRate { 0.0 };
    std::atomic<int> captureChannels { 0 };
    std::atomic<bool> captureRecording { false };
    std::atomic<bool> captureStoppedByItself { false };
    std::atomic<bool> capturePaused { false };
    std::atomic<int> captureWritten { 0 };
    std::atomic<int> capturePeakCount { 0 };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SerumFinderAudioProcessor)
};
