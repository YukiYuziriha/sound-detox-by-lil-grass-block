#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <memory>
#include "BackendClient.h"
#include "PluginProcessor.h"
#include "SFTheme.h"
#include "SystemAudioRecorder.h"

namespace sf
{
class AboutOverlay;  // SFAbout.h, shared with the setup
}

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

    // Register buttons in a match row: +1 draws an up arrow (high register), -1 a down arrow
    // (low register), 0 none. "Recommended" outlines the register closest to the query.
    void setRegisterArrow(int direction)
    {
        if (arrow != direction)
        {
            arrow = direction;
            repaint();
        }
    }

    void setRecommended(bool shouldBeRecommended)
    {
        if (recommended != shouldBeRecommended)
        {
            recommended = shouldBeRecommended;
            repaint();
        }
    }

    void paintButton(juce::Graphics& g, bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
    {
        auto b = getLocalBounds().toFloat().reduced(1.0f);
        auto* lf = dynamic_cast<sf::LookAndFeel*>(&getLookAndFeel());
        const sf::Palette pal = lf != nullptr ? lf->palette() : sf::makeDarkPalette();
        juce::Colour bg = playing ? pal.accent : pal.surfaceAlt.overlaidWith(pal.border.withAlpha(0.5f));
        if (!isEnabled())
            bg = pal.surfaceAlt;
        else if (shouldDrawButtonAsDown)
            bg = bg.darker(0.2f);
        else if (shouldDrawButtonAsHighlighted)
            bg = bg.brighter(0.15f);

        g.setColour(bg);
        g.fillRoundedRectangle(b, 5.0f);
        if (recommended && !playing && isEnabled())
        {
            g.setColour(pal.accent);
            g.drawRoundedRectangle(b.reduced(0.75f), 5.0f, 1.5f);
        }

        g.setColour(!isEnabled() ? pal.faint : (playing ? pal.accentText : pal.text));
        const float r = juce::jmin(b.getWidth(), b.getHeight()) * 0.28f;
        float cx = b.getCentreX();
        const float cy = b.getCentreY();

        if (arrow != 0)
        {
            // Arrow on the right, play / pause icon moved left to make room.
            const float ax = cx + r * 0.95f;
            cx -= r * 0.55f;
            const float tipY = cy - static_cast<float>(arrow) * r * 0.95f;
            const float tailY = cy + static_cast<float>(arrow) * r * 0.95f;
            const float head = r * 0.55f;
            juce::Path a;
            a.startNewSubPath(ax, tailY);
            a.lineTo(ax, tipY);
            a.startNewSubPath(ax - head, tipY + static_cast<float>(arrow) * head);
            a.lineTo(ax, tipY);
            a.lineTo(ax + head, tipY + static_cast<float>(arrow) * head);
            g.strokePath(a, juce::PathStrokeType(1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }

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
    bool recommended { false };
    int arrow { 0 };
};

// "Record PC Audio" with a red record dot before the text; a red stop square while recording.
// The icon is drawn, not an emoji: emoji glyphs are not in every font JUCE may pick.
class RecordButton : public juce::TextButton
{
public:
    RecordButton() : juce::TextButton("Record PC Audio") {}

    void setRecording(bool shouldShowRecording)
    {
        if (recording != shouldShowRecording)
        {
            recording = shouldShowRecording;
            repaint();
        }
    }

    void paintButton(juce::Graphics& g, bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
    {
        auto& lf = getLookAndFeel();
        lf.drawButtonBackground(g, *this, findColour(juce::TextButton::buttonColourId),
                                shouldDrawButtonAsHighlighted, shouldDrawButtonAsDown);

        auto* sfLf = dynamic_cast<sf::LookAndFeel*>(&lf);
        const sf::Palette pal = sfLf != nullptr ? sfLf->palette() : sf::makeDarkPalette();
        // Sits in the 22 px title row, where the theme's height-based button font is too small.
        const juce::Font font(juce::FontOptions(juce::jmin(13.0f, static_cast<float>(getHeight()) * 0.56f)));
        const float textW = juce::GlyphArrangement::getStringWidth(font, getButtonText());
        const float icon = juce::jmin(10.0f, static_cast<float>(getHeight()) * 0.42f);
        const float gap = 6.0f;
        const float x = juce::jmax(6.0f, (static_cast<float>(getWidth()) - (icon + gap + textW)) * 0.5f);
        const float cy = static_cast<float>(getHeight()) * 0.5f;

        juce::Colour red = pal.danger;
        juce::Colour textCol = recording ? pal.danger : pal.text;
        if (!isEnabled())
        {
            red = red.withMultipliedAlpha(0.5f);
            textCol = textCol.withMultipliedAlpha(0.5f);
        }
        g.setColour(red);
        if (recording)
            g.fillRoundedRectangle(x, cy - icon * 0.5f, icon, icon, 2.0f);
        else
            g.fillEllipse(x, cy - icon * 0.5f, icon, icon);

        const float textX = x + icon + gap;
        g.setFont(font);
        g.setColour(textCol);
        g.drawText(getButtonText(),
                   juce::Rectangle<float>(textX, 0.0f, juce::jmax(0.0f, static_cast<float>(getWidth()) - textX - 4.0f),
                                          static_cast<float>(getHeight())),
                   juce::Justification::centredLeft, true);
    }

private:
    bool recording { false };
};

namespace sf
{
// Small button with a down chevron (menu of options for the button on its left).
class DropdownArrowButton : public juce::TextButton
{
public:
    DropdownArrowButton() : juce::TextButton("Recording source") {}

    void paintButton(juce::Graphics& g, bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
    {
        auto& lf = getLookAndFeel();
        lf.drawButtonBackground(g, *this, findColour(juce::TextButton::buttonColourId),
                                shouldDrawButtonAsHighlighted, shouldDrawButtonAsDown);
        auto* sfLf = dynamic_cast<sf::LookAndFeel*>(&lf);
        const sf::Palette pal = sfLf != nullptr ? sfLf->palette() : sf::makeDarkPalette();
        const float cx = static_cast<float>(getWidth()) * 0.5f;
        const float cy = static_cast<float>(getHeight()) * 0.5f + 1.0f;
        const float w = juce::jmin(8.0f, static_cast<float>(getWidth()) * 0.36f);
        juce::Path chevron;
        chevron.startNewSubPath(cx - w * 0.5f, cy - w * 0.25f);
        chevron.lineTo(cx, cy + w * 0.25f);
        chevron.lineTo(cx + w * 0.5f, cy - w * 0.25f);
        g.setColour(isEnabled() ? pal.text : pal.faint);
        g.strokePath(chevron, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
};
} // namespace sf

// Yellow "Pause" / "Resume" next to the Record button, shown only while recording.
class PauseRecordButton : public juce::TextButton
{
public:
    PauseRecordButton() : juce::TextButton("Pause") {}

    void setPaused(bool shouldShowPaused)
    {
        if (paused != shouldShowPaused)
        {
            paused = shouldShowPaused;
            setButtonText(paused ? "Resume" : "Pause");
            repaint();
        }
    }
    bool isPaused() const { return paused; }

    void paintButton(juce::Graphics& g, bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
    {
        auto& lf = getLookAndFeel();
        lf.drawButtonBackground(g, *this, findColour(juce::TextButton::buttonColourId),
                                shouldDrawButtonAsHighlighted, shouldDrawButtonAsDown);

        auto* sfLf = dynamic_cast<sf::LookAndFeel*>(&lf);
        const sf::Palette pal = sfLf != nullptr ? sfLf->palette() : sf::makeDarkPalette();
        const juce::Font font(juce::FontOptions(juce::jmin(13.0f, static_cast<float>(getHeight()) * 0.56f)));
        const float textW = juce::GlyphArrangement::getStringWidth(font, getButtonText());
        const float icon = juce::jmin(10.0f, static_cast<float>(getHeight()) * 0.42f);
        const float gap = 6.0f;
        const float x = juce::jmax(6.0f, (static_cast<float>(getWidth()) - (icon + gap + textW)) * 0.5f);
        const float cy = static_cast<float>(getHeight()) * 0.5f;

        juce::Colour yellow = pal.warning;
        if (!isEnabled())
            yellow = yellow.withMultipliedAlpha(0.5f);
        g.setColour(yellow);
        if (paused)
        {
            juce::Path tri;  // Resume: play triangle
            tri.addTriangle(x, cy - icon * 0.5f, x, cy + icon * 0.5f, x + icon, cy);
            g.fillPath(tri);
        }
        else
        {
            const float barW = icon * 0.34f;  // Pause: two bars
            g.fillRoundedRectangle(x, cy - icon * 0.5f, barW, icon, 1.0f);
            g.fillRoundedRectangle(x + icon - barW, cy - icon * 0.5f, barW, icon, 1.0f);
        }

        const float textX = x + icon + gap;
        g.setFont(font);
        g.setColour(yellow);
        g.drawText(getButtonText(),
                   juce::Rectangle<float>(textX, 0.0f, juce::jmax(0.0f, static_cast<float>(getWidth()) - textX - 4.0f),
                                          static_cast<float>(getHeight())),
                   juce::Justification::centredLeft, true);
    }

private:
    bool paused { false };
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
    void playMatchAtRow(int row);  // the register closest to the query (double-click)
    void playMatchRegisterAtRow(int row, bool lowRegister);
    void revealMatchAtRow(int row);
    void dragMatchAtRow(int row);
    bool isPathCurrentlyPlaying(const juce::String& path) const;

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
    class BrandButton;
    class WaveformSelectorComponent;

    enum class ActiveTab
    {
        Search = 0,
        Settings = 1
    };

    void timerCallback() override;
    void setDarkTheme(bool dark);
    void refreshTheme(const sf::Palette& oldPal);
    void applyThemeColours(const sf::Palette& oldPal);
    static void repaintAll(juce::Component& c);
    static juce::Colour colourForTone(SerumFinderAudioProcessor::UiState::InfoTone tone);
    void setQueryInfo(const juce::String& text, SerumFinderAudioProcessor::UiState::InfoTone tone);
    void setStatusInfo(const juce::String& text, SerumFinderAudioProcessor::UiState::InfoTone tone);
    void analyzeLoadedSampleFile(const juce::File& file, bool resetSelection = true);
    void syncSearchControlsFromState();
    bool shouldShowLongAudioHint() const;
    int getDropZoneHeight() const;
    juce::Rectangle<int> getDropZoneTitleBounds() const;
    void onSelectionChanged(bool isFinal);
    void switchTab(ActiveTab tab);
    void showAbout(bool shouldShow);
    void updateBackendHealthAsync();
    void applyBackendStatus(const BackendStatus& st);
    void restartBackendAsync();
    void layoutHeader();
    void loadSampleFile(const juce::File& file, bool autoSearch);
    void clearLoadedSample();
    void togglePlayFile(const juce::File& file, const juce::String& displayLabel, double startSec = 0.0, double endSec = -1.0);
    void seekAndPlayLoadedSample(double seekSec);
    void updatePlaybackIcons();
    void runSearchForFile(const juce::File& file);
    void scheduleSelectionSearch();
    // Desktop app on Windows: record what the computer plays (WASAPI loopback).
    bool canRecordSystemAudio() const;
    void showRecordSourceMenu();                 // the arrow next to Record: pick + remember the device
    void startSystemRecordingFromSavedSource();  // Record: starts at once (saved device or the default)
    void startSystemRecording(const std::wstring& deviceId, const juce::String& deviceName);
    void finishSystemRecording(bool keepAudio);
    void updateRecordingUi();
    // Capture plugin: record what passes through this insert, then search with it.
    void startCaptureRecording();
    void finishCaptureRecording(bool keepAudio);
    void setRecordButtonRecording(bool isRecording);
    void toggleRecordingPause();
    bool isRecordingPaused() const;
    // Record button in the drop zone: "Record PC Audio" (desktop app) or "Record" (Capture plugin).
    bool hasRecordButton() const;
    // Live waveform of the recording in progress, drawn where the sample waveform normally is.
    void beginLiveRecordingView(const juce::String& sourceName, double peaksPerSecond, double maxSeconds);
    void endLiveRecordingView();
    void paintLiveRecording(juce::Graphics& g, juce::Rectangle<int> titleRect);
    float recentLivePeak() const;
    double liveRecordedSeconds() const;
    int recordControlsRight() const;  // x where the drop zone title starts after the record buttons
    // Trims silence at both ends, saves Recordings/Recording <time>.wav, loads it and searches.
    // Shows `silentMessage` when there is no sound at all. Shared by both record paths.
    bool storeAndSearchRecording(const juce::AudioBuffer<float>& audio, double sampleRate,
                                 const juce::String& silentMessage);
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
    std::shared_ptr<SerumFinderAudioProcessor::UiState> uiState;
    // Shared with background HTTP threads, so a request still running when the editor
    // closes keeps the client alive instead of touching a destroyed member.
    std::shared_ptr<BackendClient> backend { std::make_shared<BackendClient>() };
    // Atomic lifetime flag read by background threads (SafePointer is message-thread-only in JUCE).
    std::shared_ptr<std::atomic<bool>> alive { std::make_shared<std::atomic<bool>>(true) };
    // One health check / status poll in flight at a time (the timer would otherwise pile them up)
    std::shared_ptr<std::atomic<bool>> healthBusy { std::make_shared<std::atomic<bool>>(false) };
    std::shared_ptr<std::atomic<bool>> pollBusy { std::make_shared<std::atomic<bool>>(false) };
    std::shared_ptr<std::atomic<bool>> restartBusy { std::make_shared<std::atomic<bool>>(false) };
    sf::LookAndFeel lookAndFeel;  // declared before every child component, destroyed after them
    sf::ThemeToggle themeToggle;
    sf::InfoButton infoButton;  // opens the About panel, like the logo
    juce::TooltipWindow tooltipWindow { this, 500 };

    bool isDragOver { false };
    bool isIndexing { false };
    bool isDraggingOut { false };
    bool configLoaded { false };
    bool indexStatusLoaded { false };
    bool backendOnline { false };
    bool backendFailed { false };  // Error state: shows "Error (reason) ->" and the Restart button
    int tickCounter { 0 };
    juce::AudioFormatManager queryFormatManager;

    // Header (logo + title is a button that opens the About panel)
    std::unique_ptr<BrandButton> brandButton;
    std::unique_ptr<sf::AboutOverlay> aboutOverlay;  // SFAbout.h
    struct ClickListener : juce::MouseListener
    {
        std::function<void()> onClick;
        void mouseUp(const juce::MouseEvent& e) override
        {
            if (onClick && e.mouseWasClicked())
                onClick();
        }
    };

    juce::Label statusLabel;
    ClickListener statusClickListener;      // Error state: click the message to reveal server.log
    juce::Rectangle<int> statusArrowArea;   // between the error text and the Restart button
    juce::TextButton restartBackendBtn { "Restart" };
    juce::TextButton searchTabBtn { "Search" };
    juce::TextButton settingsTabBtn { "Libraries & Indexer" };

    // Search view controls
    PlayPauseButton inputPlayPauseBtn;
    std::unique_ptr<WaveformSelectorComponent> waveformSelector;
    juce::Label longAudioHintLabel;
    juce::TextButton browseAudioBtn { "Browse / Replace..." };
    juce::TextButton clearInputBtn { "Clear" };
    RecordButton recordBtn;  // top-left corner of the drop zone (Windows desktop app, Capture plugin)
    std::unique_ptr<sf::SystemAudioRecorder> recorder;
    juce::String recordingDeviceName;
    bool liveRecording { false };      // either record path is running
    std::vector<float> livePeaks;      // 0..1 per step, oldest first
    double livePeaksPerSec { 30.0 };
    double liveMaxSec { 60.0 };
    juce::Rectangle<int> liveWaveArea; // set in resized()
    PauseRecordButton pauseRecordBtn;  // right of recordBtn while recording
    sf::DropdownArrowButton recordSourceBtn;  // desktop app: right of recordBtn, picks the device
    // Moving the fragment re-runs the search after a short pause (0 = nothing pending).
    juce::uint32 selectionSearchDueMs { 0 };
    juce::Label volumeLabel { {}, "Vol:" };
    juce::Slider volumeSlider;
    juce::ComboBox synthFilterBox;
    juce::ToggleButton excludeArpsToggle { "Hide Arps" };
    juce::Label topKLabel { {}, "Top-K:" };
    juce::Slider topKSlider;
    juce::TextButton searchNowBtn { "Search" };
    juce::Label queryInfoLabel;
    juce::ListBox resultsListBox;

    // Settings & Indexer view controls
#if JUCE_MAC
    juce::Label s1PluginLbl { {}, "Serum 1 Plugin (.vst/.vst3):" };
#else
    juce::Label s1PluginLbl { {}, "Serum 1 Plugin (.dll/.vst3):" };
#endif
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
    juce::ToggleButton retryFailedToggle { "Retry Failed" };

    double indexProgressValue { 0.0 };
    juce::ProgressBar indexProgressBar { indexProgressValue };
    juce::Label indexStatsLabel;
    juce::TextEditor indexLogBox;

    std::unique_ptr<juce::FileChooser> fileChooser;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SerumFinderAudioProcessorEditor)
};
