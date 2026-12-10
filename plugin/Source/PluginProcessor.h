#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <memory>
#include <optional>
#include <vector>
#include "BackendClient.h"
#include "ReferenceCapture.h"
#include "SamplerEngine.h"

class SerumFinderAudioProcessor : public juce::AudioProcessor
{
public:
    struct UiState
    {
        enum class InfoTone { Muted = 0, Success, Warning, Danger };

        int activeTab { 0 };
        bool includeSamples { true };
        bool includePresets { true };
        bool excludeArps { true };
        bool deepMatch { false };
        int topK { 7 };
        int editorWidth { 820 };
        int editorHeight { 580 };

        // Reference history for the back / forward buttons (newest last).
        struct RefEntry { juce::File file; juce::String name; double start { 0.0 }, end { 0.0 }; };
        std::vector<RefEntry> refHistory;
        int refHistoryPos { -1 };
        bool refNavigating { false };
        bool refHistoryLoaded { false };
        bool historyView { false };  // History tab: `matches` shows refHistory (real results in savedMatches)

        juce::File loadedSampleFile;
        double loadedSampleDurationSec { 0.0 };
        double selectionStartSec { 0.0 };
        double selectionEndSec { 0.0 };
        bool loadedSampleValid { false };
        bool loadedSamplePlayable { false };
        juce::String loadedSampleError;
        std::vector<float> loadedWaveformPeaks;

        juce::Array<SearchMatch> matches;
        // Saved results (favorites.json). While favoritesView is on, `matches` shows them and the real
        // search results wait in savedMatches / savedRequest.
        juce::Array<SearchMatch> favorites;
        bool favoritesLoaded { false };
        bool favoritesView { false };
        juce::Array<SearchMatch> savedMatches;
        SearchRequest savedRequest;
        SearchRequest resultsRequest; // Empty for matches restored without their original search context.
        bool resultActionPending { false };
        juce::File pendingTrashFile;
        std::optional<SearchRequest> deferredSearch; // Latest search requested while a result action writes.
        bool isSearching { false };
        juce::uint64 searchGeneration { 0 };
#if JUCE_MAC
        juce::String queryInfoText { "Drop any sample from Finder or your DAW browser." };
#else
        juce::String queryInfoText { "Drop any sample from Explorer or your DAW browser." };
#endif
        InfoTone queryInfoTone { InfoTone::Muted };

        juce::String currentlyPlayingPath;
        juce::String statusText { "Connecting to backend..." };
        InfoTone statusTone { InfoTone::Muted };
    };

    explicit SerumFinderAudioProcessor(bool trackInputEffect = false);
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

    bool isStandaloneCapture() const;
    bool supportsReferenceCapture() const { return trackEffect || isStandaloneCapture(); }
    std::vector<sf::CaptureEndpoint> captureEndpoints() const;
    bool startReferenceCapture(const juce::String& endpointId = {});
    void stopReferenceCapture();
    sf::CaptureSnapshot referenceCaptureSnapshot() const { return referenceCapture.snapshot(); }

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

    // MIDI mode: the dry signal is muted and the selected result is played by notes (repitched sampler).
    void setMidiMode(bool on) { midiMode.store(on, std::memory_order_relaxed); }
    bool isMidiMode() const { return midiMode.load(std::memory_order_relaxed); }
    void setSamplerRoot(int note);
    int getSamplerRoot() const { return samplerRoot.load(std::memory_order_relaxed); }
    void loadSamplerSound(const juce::File& file, int rootOverride = -1); // worker-thread decode; latest wins; -1 = use the root combo

    // UI/search state persists across DAW editor close/reopen (e.g. switching to Serum in FL Studio)
    std::shared_ptr<UiState> getUiState() const { return uiState; }

private:
    const bool trackEffect;
    sf::ReferenceCapture referenceCapture;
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

    sf::SamplerEngine sampler;
    std::atomic<bool> midiMode { false };
    std::atomic<int> samplerRoot { 60 };
    bool midiModeApplied { false };
    const juce::MidiBuffer noMidi;
    juce::SmoothedValue<float> dryGain { 1.0f };
    std::atomic<juce::uint32> samplerLoadGen { 0 };
    std::vector<std::shared_ptr<const sf::SamplerSound>> samplerKeepAlive; // owned by the loader thread only
    juce::ThreadPool decodePool { 1 }; // last member: destroyed first, waits for a running decode

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SerumFinderAudioProcessor)
};
