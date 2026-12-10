#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <memory>
#include "BackendClient.h"
#include "PluginProcessor.h"
#include "SFTheme.h"

class PlayPauseButton : public juce::Button
{
public:
    PlayPauseButton() : juce::Button("PlayPause") {}

    void setPlaying(bool shouldBePlaying)
    {
        if (playing != shouldBePlaying)
        {
            playing = shouldBePlaying;
            repaint();
        }
    }

    bool isPlaying() const { return playing; }

    void paintButton(juce::Graphics& g, bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
    {
        auto b = getLocalBounds().toFloat().reduced(1.0f);
        auto* lf = dynamic_cast<sf::LookAndFeel*>(&getLookAndFeel());
        const sf::Palette pal = lf != nullptr ? lf->palette() : sf::makeDarkPalette();
        const auto signal = playing ? pal.secondary : pal.border;
        auto bg = playing ? pal.surfaceAlt.interpolatedWith(pal.secondary, 0.13f) : pal.surfaceAlt;
        if (!isEnabled())
            bg = pal.surfaceAlt;
        else if (shouldDrawButtonAsDown)
            bg = bg.darker(0.2f);
        else if (shouldDrawButtonAsHighlighted)
            bg = bg.brighter(0.15f);

        g.setColour(bg);
        g.fillRect(b);
        g.setColour(hasKeyboardFocus(false) ? pal.accent : isEnabled() ? signal : pal.border);
        g.drawRect(b, 1.0f);

        g.setColour(!isEnabled() ? pal.faint : (playing ? pal.secondary : pal.text));
        const float cx = b.getCentreX();
        const float cy = b.getCentreY();
        const float r = juce::jmin(b.getWidth(), b.getHeight()) * 0.28f;

        if (playing)
        {
            const float barW = juce::jmax(2.5f, r * 0.55f);
            const float gap = barW * 0.7f;
            const float barH = r * 1.9f;
            g.fillRoundedRectangle(cx - gap * 0.5f - barW, cy - barH * 0.5f, barW, barH, 1.0f);
            g.fillRoundedRectangle(cx + gap * 0.5f, cy - barH * 0.5f, barW, barH, 1.0f);
        }
        else
        {
            juce::Path tri;
            tri.addTriangle(cx - r * 0.65f, cy - r * 0.95f,
                            cx - r * 0.65f, cy + r * 0.95f,
                            cx + r * 0.95f, cy);
            g.fillPath(tri);
        }
    }

private:
    bool playing { false };
};

class SerumFinderAudioProcessorEditor : public juce::AudioProcessorEditor,
                                        public juce::FileDragAndDropTarget,
                                        public juce::DragAndDropContainer,
                                        public juce::ListBoxModel,
                                        private juce::Timer
{
public:
    explicit SerumFinderAudioProcessorEditor(SerumFinderAudioProcessor&);
    ~SerumFinderAudioProcessorEditor() override;

    void paint(juce::Graphics&) override;
    void resized() override;
#if JUCE_WINDOWS
    void parentHierarchyChanged() override;
#endif

    // FileDragAndDropTarget
    bool isInterestedInFileDrag(const juce::StringArray& files) override;
    void fileDragEnter(const juce::StringArray&, int, int) override;
    void fileDragExit(const juce::StringArray&) override;
    void filesDropped(const juce::StringArray& files, int, int) override;

    // ListBoxModel
    int getNumRows() override;
    void paintListBoxItem(int rowNumber, juce::Graphics& g, int width, int height, bool rowIsSelected) override;
    juce::Component* refreshComponentForRow(int rowNumber, bool isRowSelected, juce::Component* existingComponentToUpdate) override;
    void listBoxItemDoubleClicked(int row, const juce::MouseEvent&) override;
    void returnKeyPressed(int row) override;
    void selectedRowsChanged(int lastRowSelected) override;
    bool keyPressed(const juce::KeyPress& key) override;

    // Actions triggered by row components
    void playMatchAtRow(int row);
    void revealMatchAtRow(int row);
    void dragMatchAtRow(int row);
    bool isPathCurrentlyPlaying(const juce::String& path) const;

private:
    struct LibraryEntry
    {
        juce::String name;
        juce::String source { "preset" };
        juce::String path;
        bool enabled { true };
    };

    class ResultRowComponent;
    class LibrariesListModel;
    class LibraryRowComponent;
    class BrandButton;
    class AboutOverlay;
    class WaveformSelectorComponent;

    enum class ActiveTab
    {
        Search = 0,
        Settings = 1,
        History = 2
    };

    void timerCallback() override;
    void setTheme(sf::Theme theme);
    void refreshTheme(const sf::Palette& oldPal);
    void applyThemeColours(const sf::Palette& oldPal);
    static void repaintAll(juce::Component& c);
    static juce::Colour colourForTone(SerumFinderAudioProcessor::UiState::InfoTone tone);
    void setQueryInfo(const juce::String& text, SerumFinderAudioProcessor::UiState::InfoTone tone);
    void setStatusInfo(const juce::String& text, SerumFinderAudioProcessor::UiState::InfoTone tone);
    void analyzeLoadedSampleFile(const juce::File& file, bool resetSelection = true);
    void syncSearchControlsFromState();
    bool shouldShowLongAudioHint() const;
    juce::Rectangle<int> getDropZoneBounds() const;
    juce::Rectangle<int> getDropZoneTitleBounds() const;
    void onSelectionChanged(bool isFinal);
    void switchTab(ActiveTab tab);
    void showAbout(bool shouldShow);
    void updateBackendHealthAsync();
    void applyBackendStatus(const BackendStatus& st);
    void restartBackendAsync();
    bool loadSampleFile(const juce::File& file, bool autoSearch, std::vector<float>* capturedPeaks = nullptr);
    void loadPresetAsReference(const juce::File& preset);
    void recordReference(const juce::File& file);
    void loadFavorites();
    void saveFavorites() const;
    bool isFavorite(const SearchMatch& match) const;
    void toggleFavorite(const SearchMatch& match);
    void setFavoritesView(bool on);
    void stepReferenceHistory(int direction);
    void gotoReference(int index);
    void loadReferenceHistory();
    void saveReferenceHistory() const;
    void enterHistoryView();
    void leaveHistoryView(bool restoreResults);
    void openHistoryRow(int row);
    void clearLoadedSample();
    void togglePlayFile(const juce::File& file, const juce::String& displayLabel, double startSec = 0.0, double endSec = -1.0);
    void seekAndPlayLoadedSample(double seekSec);
    void updatePlaybackIcons();
    using UiState = SerumFinderAudioProcessor::UiState;
    struct CaptureUiState
    {
        juce::uint64 handledGeneration = 0;
        juce::String endpointId, endpointLabel, error;
    };
    static CaptureUiState& captureUiFor(const std::shared_ptr<UiState>& state);
    bool captureInProgress() const { return captureActive || captureFinishing; }
    void toggleCapture();
    void refreshCapture();
    void syncCaptureControls();
#if JUCE_WINDOWS
    void chooseCaptureEndpoint();
#endif
    static SerumFinderAudioProcessorEditor* editorForState(const std::shared_ptr<UiState>& state);
    void runSearchForFile(const juce::File& file);
    static void startSearch(std::shared_ptr<UiState> state, std::shared_ptr<BackendClient> client,
                            SearchRequest request, juce::String action = {});
    static bool startDeferredSearch(const std::shared_ptr<UiState>& state, const std::shared_ptr<BackendClient>& client);
    void showResultMenu(const SearchMatch& match, juce::uint64 generation, juce::PopupMenu::Options options);
    bool canActOnResult(juce::uint64 generation, const SearchMatch& match) const;
    bool canTrashOriginal(const SearchMatch& match) const;
    void saveResultRating(juce::uint64 generation, const SearchMatch& match, int rating);
    void confirmTrashResult(juce::uint64 generation, const SearchMatch& match);
    void trashResult(juce::uint64 generation, const SearchMatch& match);
    void searchFiltersChanged();
    bool hasEnabledSource() const;
    void setIndexRunning(bool running);
    void refreshIndexStatusDisplay();
    juce::var makeConfigPayload() const;
    void populateLocalDefaults();
    void addOrUpdateLibrary(const juce::String& name, const juce::String& source, const juce::String& path, bool enabled);
    void addExistingFolderInteractive();
    void createNewFolderInteractive();
    void toggleLibraryEnabled(int row, bool enabled);
    void removeLibraryAtRow(int row);
    void loadConfigAsync();
    void autoDetectPathsAsync();
    void saveConfigAsync();
    void startIndexingAsync();
    void stopIndexingAsync();
    void pollIndexStatusAsync();
    void browseForFile(juce::TextEditor& target, const juce::String& title, const juce::String& patterns);
    void browseForFolder(juce::TextEditor& target, const juce::String& title);

    SerumFinderAudioProcessor& audioProcessor;
    std::shared_ptr<SerumFinderAudioProcessor::UiState> uiState;
    CaptureUiState& captureUi;
    const bool standaloneCapture;
    bool captureActive = false, captureFinishing = false;
    float captureLevel = 0.0f;
    double captureSeconds = 0.0;
    juce::String captureSource;
    juce::uint64 capturePeakGeneration = 0;
    std::vector<float> capturePeaks;
    juce::Rectangle<int> captureMeterBounds;
    // Shared with background HTTP threads, so a request still running when the editor
    // closes keeps the client alive instead of touching a destroyed member.
    std::shared_ptr<BackendClient> backend { std::make_shared<BackendClient>() };
    // Atomic lifetime flag read by background threads (SafePointer is message-thread-only in JUCE).
    std::shared_ptr<std::atomic<bool>> alive { std::make_shared<std::atomic<bool>>(true) };
    // One health check / status poll in flight at a time (the timer would otherwise pile them up)
    std::shared_ptr<std::atomic<bool>> healthBusy { std::make_shared<std::atomic<bool>>(false) };
    std::shared_ptr<std::atomic<bool>> restartBusy { std::make_shared<std::atomic<bool>>(false) };
    juce::TooltipWindow tooltipWindow { this, 500 };
    bool backendOnline { false };
    bool backendFailed { false };  // Error state: shows the Restart button
    struct ClickListener : juce::MouseListener
    {
        std::function<void()> onClick;
        void mouseUp(const juce::MouseEvent& e) override
        {
            if (onClick && e.mouseWasClicked())
                onClick();
        }
    };
    ClickListener statusClickListener;  // Error state: click the message to reveal server.log
    juce::TextButton restartBackendBtn { "Restart" };
    std::shared_ptr<std::atomic<bool>> pollBusy { std::make_shared<std::atomic<bool>>(false) };
    sf::LookAndFeel lookAndFeel;  // declared before every child component, destroyed after them
    sf::ThemeToggle themeToggle;

    bool isDragOver { false };
    bool isIndexing { false };
    bool indexStartPending { false };
    bool configRequestPending { false };
    bool folderScanPending { false };
    bool isDraggingOut { false };
    bool configLoaded { false };
    bool indexStatusLoaded { false };
    int tickCounter { 0 };
    juce::AudioFormatManager queryFormatManager;

    // Header (logo + title is a button that opens the About panel)
    std::unique_ptr<BrandButton> brandButton;
#if JUCE_WINDOWS
    juce::TextButton pinButton { "Pin" };
    juce::TextButton endpointButton { "Windows default" };
#endif
    std::unique_ptr<AboutOverlay> aboutOverlay;
    juce::Label statusLabel;
    juce::Label scanStatusLabel;
    double ongoingProgress { 0.0 };
    juce::ProgressBar ongoingProgressBar { ongoingProgress };
    class TabButton : public juce::TextButton
    {
    public:
        using juce::TextButton::TextButton;
        void paintButton(juce::Graphics&, bool highlighted, bool down) override;
    };
    TabButton searchTabBtn { "Search" };
    TabButton historyTabBtn { "History" };
    TabButton settingsTabBtn { "Libraries & Indexer" };
    juce::String pendingRefName;  // display name for the next recorded reference (dropped presets)

    // Search view controls
    juce::TextButton recordButton { "Record" };
    juce::Label captureErrorLabel;
    PlayPauseButton inputPlayPauseBtn;
    std::unique_ptr<WaveformSelectorComponent> waveformSelector;
    juce::Label longAudioHintLabel;
    juce::TextButton browseAudioBtn { "Browse / Replace..." };
    juce::TextButton clearInputBtn { "Clear" };
    juce::TextButton refBackBtn { "<" }, refForwardBtn { ">" };
    juce::Label volumeLabel { {}, "Vol:" };
    juce::Slider volumeSlider;
    juce::ToggleButton samplesToggle { "Samples" };
    juce::ToggleButton favsToggle { "Favs" };
    juce::ToggleButton presetsToggle { "Serum Presets" };
    juce::ToggleButton excludeArpsToggle { "Hide Arps" };
    juce::ToggleButton deepToggle { "Deep" };
    juce::ToggleButton midiToggle { "MIDI" };
    juce::ComboBox rootCombo;
    void syncSamplerToSelection();
    juce::Label topKLabel { {}, "Top-K:" };
    juce::Slider topKSlider;
    juce::TextButton searchNowBtn { "Search" };
    juce::Label queryInfoLabel;
    juce::ListBox resultsListBox;

    // Settings & Indexer view controls
    juce::Label s2PluginLbl { {}, "Serum 2 Plugin (.vst3):" };
    juce::TextEditor s2PluginEdit;
    juce::TextButton s2PluginBrowse { "..." };

    juce::Label libsHeaderLbl { {}, "Library Roots" };
    juce::TextButton addFolderBtn { "+ Add folder..." };
    juce::TextButton createLibBtn { "Create Preset Folder..." };
    juce::TextButton detectPathsBtn { "Auto-Detect" };
    juce::TextButton saveConfigBtn { "Save Paths" };
    juce::Array<LibraryEntry> libraries;
    std::unique_ptr<LibrariesListModel> librariesModel;
    juce::ListBox librariesListBox;

    juce::TextButton startIndexBtn { "Start / Resume Indexing" };
    juce::TextButton stopIndexBtn { "Pause" };
    juce::ToggleButton retryFailedToggle { "Retry Failed" };

    double indexProgressValue { 0.0 };
    juce::ProgressBar indexProgressBar { indexProgressValue };
    juce::Label indexStatsLabel;
    juce::TextEditor indexLogBox;

    std::unique_ptr<juce::FileChooser> fileChooser;
    juce::ScopedMessageBox resultDialog;
    std::unique_ptr<juce::AlertWindow> trashConfirmation;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SerumFinderAudioProcessorEditor)
};
