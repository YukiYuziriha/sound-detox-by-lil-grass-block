#pragma once

#include <JuceHeader.h>
#include "BackendClient.h"
#include "PluginProcessor.h"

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

    // Actions triggered by row components
    void playMatchAtRow(int row);
    void revealMatchAtRow(int row);
    void dragMatchAtRow(int row);

private:
    struct LibraryEntry
    {
        juce::String name;
        juce::String synth { "serum1" };
        juce::String path;
        bool enabled { true };
    };

    class ResultRowComponent;
    class LibrariesListModel;
    class LibraryRowComponent;

    enum class ActiveTab
    {
        Search = 0,
        Settings = 1
    };

    void timerCallback() override;
    void switchTab(ActiveTab tab);
    void updateBackendHealthAsync(bool autoStartIfDown);
    void loadSampleFile(const juce::File& file, bool autoSearch);
    void clearLoadedSample();
    void runSearchForFile(const juce::File& file);
    void populateLocalDefaults();
    void addOrUpdateLibrary(const juce::String& name, const juce::String& synth, const juce::String& path, bool enabled);
    void addExistingFolderInteractive();
    void createNewFolderInteractive();
    void toggleLibraryEnabled(int row, bool enabled);
    void toggleLibrarySynth(int row);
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
    BackendClient backend;

    ActiveTab activeTab { ActiveTab::Search };
    bool isDragOver { false };
    bool isSearching { false };
    bool isIndexing { false };
    bool isDraggingOut { false };
    bool configLoaded { false };
    int tickCounter { 0 };
    juce::AudioFormatManager queryFormatManager;
    juce::File loadedSampleFile;
    double loadedSampleDurationSec { 0.0 };
    bool loadedSampleValid { false };
    std::vector<float> loadedWaveformPeaks;

    // Header
    juce::Label titleLabel;
    juce::Label statusLabel;
    juce::TextButton searchTabBtn { "Search" };
    juce::TextButton settingsTabBtn { "Libraries & Indexer" };

    // Search view controls
    juce::TextButton browseAudioBtn { "Browse / Replace..." };
    juce::TextButton playInputBtn { "Play Input" };
    juce::TextButton clearInputBtn { "Clear" };
    juce::TextButton captureTrackBtn { "Capture Track (3s)" };
    juce::TextButton stopPreviewBtn { "Stop Preview" };
    juce::ComboBox synthFilterBox;
    juce::Label topKLabel { {}, "Top-K:" };
    juce::Slider topKSlider;
    juce::TextButton searchNowBtn { "Search" };
    juce::Label queryInfoLabel;
    juce::ListBox resultsListBox;
    juce::Array<SearchMatch> matches;

    // Settings & Indexer view controls
    juce::Label s1PluginLbl { {}, "Serum 1 Plugin (.dll/.vst3):" };
    juce::TextEditor s1PluginEdit;
    juce::TextButton s1PluginBrowse { "..." };

    juce::Label s2PluginLbl { {}, "Serum 2 Plugin (.vst3):" };
    juce::TextEditor s2PluginEdit;
    juce::TextButton s2PluginBrowse { "..." };

    juce::Label libsHeaderLbl { {}, "Preset Folders:" };
    juce::TextButton addLibBtn { "+ Add Folder..." };
    juce::TextButton createLibBtn { "+ Create Folder..." };
    juce::TextButton detectPathsBtn { "Auto-Detect" };
    juce::TextButton saveConfigBtn { "Save Paths" };
    juce::Array<LibraryEntry> libraries;
    std::unique_ptr<LibrariesListModel> librariesModel;
    juce::ListBox librariesListBox;

    juce::TextButton startIndexBtn { "Start / Resume Indexing" };
    juce::TextButton stopIndexBtn { "Stop" };

    double indexProgressValue { 0.0 };
    juce::ProgressBar indexProgressBar { indexProgressValue };
    juce::Label indexStatsLabel;
    juce::TextEditor indexLogBox;

    std::unique_ptr<juce::FileChooser> fileChooser;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SerumFinderAudioProcessorEditor)
};
