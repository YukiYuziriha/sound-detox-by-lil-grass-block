#include "PluginEditor.h"

namespace
{
const juce::Colour kBgDark      = juce::Colour(0xff14171d);
const juce::Colour kPanelBg     = juce::Colour(0xff1d222b);
const juce::Colour kRowBg       = juce::Colour(0xff232934);
const juce::Colour kRowSelected = juce::Colour(0xff2b374b);
const juce::Colour kAccent      = juce::Colour(0xff38bdf8);
const juce::Colour kAccentGreen = juce::Colour(0xff34d399);
const juce::Colour kTextMain    = juce::Colour(0xffe6edf3);
const juce::Colour kTextMuted   = juce::Colour(0xff8b949e);

bool isSupportedAudioFile(const juce::File& f)
{
    auto ext = f.getFileExtension().toLowerCase();
    return ext == ".wav" || ext == ".mp3" || ext == ".flac" || ext == ".aif" || ext == ".aiff" || ext == ".ogg";
}
} // namespace

class SerumFinderAudioProcessorEditor::ResultRowComponent : public juce::Component
{
public:
    class DragHandleComponent : public juce::Component
    {
    public:
        DragHandleComponent(SerumFinderAudioProcessorEditor& ownerRef, int& rowRef)
            : owner(ownerRef), rowIndexRef(rowRef)
        {
            setMouseCursor(juce::MouseCursor::DraggingHandCursor);
        }

        void paint(juce::Graphics& g) override
        {
            auto b = getLocalBounds().toFloat().reduced(1.0f);
            g.setColour(isHovered ? juce::Colour(0xff0284c7) : juce::Colour(0xff303846));
            g.fillRoundedRectangle(b, 4.0f);
            g.setColour(juce::Colours::white);
            g.setFont(juce::Font(juce::FontOptions(11.5f, juce::Font::bold)));
            g.drawText(":: Drag", getLocalBounds(), juce::Justification::centred);
        }

        void mouseEnter(const juce::MouseEvent&) override { isHovered = true; repaint(); }
        void mouseExit(const juce::MouseEvent&) override { isHovered = false; repaint(); }

        void mouseDrag(const juce::MouseEvent& e) override
        {
            if (e.getDistanceFromDragStart() > 3)
                owner.dragMatchAtRow(rowIndexRef);
        }

    private:
        SerumFinderAudioProcessorEditor& owner;
        int& rowIndexRef;
        bool isHovered { false };
    };

    explicit ResultRowComponent(SerumFinderAudioProcessorEditor& ownerRef)
        : owner(ownerRef), dragHandle(ownerRef, rowIndex)
    {
        addAndMakeVisible(playBtn);
        addAndMakeVisible(folderBtn);
        addAndMakeVisible(dragHandle);

        playBtn.onClick = [this] { owner.playMatchAtRow(rowIndex); };
        folderBtn.onClick = [this] { owner.revealMatchAtRow(rowIndex); };
    }

    void update(int row, const SearchMatch& match, bool selected)
    {
        rowIndex = row;
        currentMatch = match;
        isSelected = selected;
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        auto bounds = getLocalBounds().reduced(2, 1);
        g.setColour(isSelected ? kRowSelected : kRowBg);
        g.fillRoundedRectangle(bounds.toFloat(), 5.0f);

        // Rank badge (#1 .. #7 gradation)
        auto rankArea = bounds.removeFromLeft(34).reduced(4, 10);
        const int rankNum = currentMatch.rank > 0 ? currentMatch.rank : (rowIndex + 1);
        juce::Colour rankCol = juce::Colour(0xff475569);
        if (rankNum == 1)
            rankCol = juce::Colour(0xff10b981);
        else if (rankNum == 2)
            rankCol = juce::Colour(0xff06b6d4);
        else if (rankNum == 3)
            rankCol = juce::Colour(0xff3b82f6);
        g.setColour(rankCol);
        g.fillRoundedRectangle(rankArea.toFloat(), 4.0f);
        g.setColour(juce::Colours::white);
        g.setFont(juce::Font(juce::FontOptions(12.0f, juce::Font::bold)));
        g.drawText("#" + juce::String(rankNum), rankArea, juce::Justification::centred);

        auto badgeArea = bounds.removeFromLeft(36).reduced(3, 10);
        bool isS2 = currentMatch.synth == "serum2";
        g.setColour(isS2 ? juce::Colour(0xff7c3aed) : juce::Colour(0xff0284c7));
        g.fillRoundedRectangle(badgeArea.toFloat(), 4.0f);
        g.setColour(juce::Colours::white);
        g.setFont(11.5f);
        g.drawText(isS2 ? "S2" : "S1", badgeArea, juce::Justification::centred);

        auto scoreArea = bounds.removeFromRight(68).reduced(4, 6);
        auto btnReserve = bounds.removeFromRight(180);
        juce::ignoreUnused(btnReserve);

        const float pctFrac = juce::jlimit(0.0f, 1.0f, static_cast<float>(currentMatch.scorePct / 100.0));
        g.setColour(rankNum == 1 ? kAccentGreen : (rankNum <= 3 ? kAccent : kTextMain));
        g.setFont(juce::Font(juce::FontOptions(13.0f, juce::Font::bold)));
        g.drawText(juce::String(currentMatch.scorePct, 1) + "%",
                   scoreArea.removeFromTop(20), juce::Justification::centredRight);

        auto barBg = scoreArea.removeFromBottom(6).toFloat();
        g.setColour(juce::Colour(0xff11161d));
        g.fillRoundedRectangle(barBg, 3.0f);
        g.setColour(rankNum == 1 ? kAccentGreen : kAccent);
        g.fillRoundedRectangle(barBg.withWidth(barBg.getWidth() * pctFrac), 3.0f);

        auto textArea = bounds.reduced(6, 4);
        g.setColour(kTextMain);
        g.setFont(juce::Font(juce::FontOptions(13.5f, juce::Font::bold)));
        g.drawText(currentMatch.presetName, textArea.removeFromTop(19), juce::Justification::centredLeft, true);

        g.setColour(kTextMuted);
        g.setFont(11.5f);
        g.drawText(currentMatch.libraryName + "  •  " + currentMatch.presetPath,
                   textArea, juce::Justification::centredLeft, true);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(6, 8);
        area.removeFromRight(72); // space for score text + bar
        dragHandle.setBounds(area.removeFromRight(60).reduced(2, 0));
        folderBtn.setBounds(area.removeFromRight(56).reduced(2, 0));
        playBtn.setBounds(area.removeFromRight(52).reduced(2, 0));
    }

    void mouseDrag(const juce::MouseEvent& e) override
    {
        if (e.getDistanceFromDragStart() > 6)
            owner.dragMatchAtRow(rowIndex);
    }

private:
    SerumFinderAudioProcessorEditor& owner;
    int rowIndex { -1 };
    bool isSelected { false };
    SearchMatch currentMatch;

    juce::TextButton playBtn { "Play" };
    juce::TextButton folderBtn { "Folder" };
    DragHandleComponent dragHandle;
};

SerumFinderAudioProcessorEditor::SerumFinderAudioProcessorEditor(SerumFinderAudioProcessor& p)
    : AudioProcessorEditor(&p), audioProcessor(p)
{
    queryFormatManager.registerBasicFormats();
    setSize(820, 580);
    setResizable(true, true);
    setResizeLimits(680, 480, 1400, 1000);

    // Header
    titleLabel.setText(audioProcessor.supportsTrackCapture() ? "SERUM FINDER FX" : "SERUM FINDER",
                       juce::dontSendNotification);
    titleLabel.setFont(juce::Font(juce::FontOptions(18.0f, juce::Font::bold)));
    titleLabel.setColour(juce::Label::textColourId, kAccent);
    addAndMakeVisible(titleLabel);

    statusLabel.setText("Connecting to backend...", juce::dontSendNotification);
    statusLabel.setColour(juce::Label::textColourId, kTextMuted);
    statusLabel.setJustificationType(juce::Justification::centredLeft);
    addAndMakeVisible(statusLabel);

    searchTabBtn.onClick = [this] { switchTab(ActiveTab::Search); };
    settingsTabBtn.onClick = [this] { switchTab(ActiveTab::Settings); };
    addAndMakeVisible(searchTabBtn);
    addAndMakeVisible(settingsTabBtn);

    // Search Controls
    browseAudioBtn.onClick = [this] {
        fileChooser = std::make_unique<juce::FileChooser>(
            "Select Reference Audio Sample",
            juce::File::getSpecialLocation(juce::File::userDocumentsDirectory),
            "*.wav;*.mp3;*.flac;*.aif;*.aiff;*.ogg");
        fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                 [this](const juce::FileChooser& fc) {
                                     auto f = fc.getResult();
                                     if (f.existsAsFile())
                                         runSearchForFile(f);
                                 });
    };
    addAndMakeVisible(browseAudioBtn);

    captureTrackBtn.onClick = [this] {
        audioProcessor.startTrackCapture(3.0);
        queryInfoLabel.setText("Capturing 3.0s from DAW track...", juce::dontSendNotification);
    };
    addAndMakeVisible(captureTrackBtn);

    stopPreviewBtn.onClick = [this] { audioProcessor.stopPreview(); };
    addAndMakeVisible(stopPreviewBtn);

    synthFilterBox.addItem("All Synths", 1);
    synthFilterBox.addItem("Serum 1", 2);
    synthFilterBox.addItem("Serum 2", 3);
    synthFilterBox.setSelectedId(1, juce::dontSendNotification);
    addAndMakeVisible(synthFilterBox);

    topKLabel.setColour(juce::Label::textColourId, kTextMuted);
    addAndMakeVisible(topKLabel);

    topKSlider.setRange(1, 20, 1);
    topKSlider.setValue(7, juce::dontSendNotification);
    topKSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    topKSlider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 36, 22);
    addAndMakeVisible(topKSlider);

    queryInfoLabel.setText("Drop any sample (<= 20s) from Explorer/FL Browser or capture track audio.", juce::dontSendNotification);
    queryInfoLabel.setColour(juce::Label::textColourId, kTextMuted);
    addAndMakeVisible(queryInfoLabel);

    resultsListBox.setModel(this);
    resultsListBox.setRowHeight(48);
    resultsListBox.setColour(juce::ListBox::backgroundColourId, kPanelBg);
    addAndMakeVisible(resultsListBox);

    // Settings & Indexer Controls
    for (auto* lbl : { &s1PluginLbl, &s2PluginLbl, &s1LibLbl, &s2LibLbl })
    {
        lbl->setColour(juce::Label::textColourId, kTextMain);
        addChildComponent(*lbl);
    }
    for (auto* ed : { &s1PluginEdit, &s2PluginEdit, &s1LibEdit, &s2LibEdit })
    {
        ed->setColour(juce::TextEditor::backgroundColourId, kPanelBg);
        ed->setColour(juce::TextEditor::textColourId, kTextMain);
        addChildComponent(*ed);
    }

    s1PluginBrowse.onClick = [this] { browseForFile(s1PluginEdit, "Select Serum 1 Plugin", "*.dll;*.vst3"); };
    s2PluginBrowse.onClick = [this] { browseForFolder(s2PluginEdit, "Select Serum2.vst3 Bundle"); };
    s1LibBrowse.onClick = [this] { browseForFolder(s1LibEdit, "Select Serum 1 Presets Folder"); };
    s2LibBrowse.onClick = [this] { browseForFolder(s2LibEdit, "Select Serum 2 Presets Folder"); };
    for (auto* btn : { &s1PluginBrowse, &s2PluginBrowse, &s1LibBrowse, &s2LibBrowse })
        addChildComponent(*btn);

    detectPathsBtn.onClick = [this] { autoDetectPathsAsync(); };
    saveConfigBtn.onClick = [this] { saveConfigAsync(); };
    startIndexBtn.onClick = [this] { startIndexingAsync(); };
    stopIndexBtn.onClick = [this] { stopIndexingAsync(); };

    for (auto* btn : { &detectPathsBtn, &saveConfigBtn, &startIndexBtn, &stopIndexBtn })
        addChildComponent(*btn);

    addChildComponent(indexProgressBar);
    indexStatsLabel.setColour(juce::Label::textColourId, kTextMuted);
    indexStatsLabel.setText("Index idle.", juce::dontSendNotification);
    addChildComponent(indexStatsLabel);

    indexLogBox.setMultiLine(true);
    indexLogBox.setReadOnly(true);
    indexLogBox.setScrollbarsShown(true);
    indexLogBox.setColour(juce::TextEditor::backgroundColourId, kPanelBg);
    indexLogBox.setColour(juce::TextEditor::textColourId, kTextMain);
    addChildComponent(indexLogBox);

    switchTab(ActiveTab::Search);
    updateBackendHealthAsync(true);
    loadConfigAsync();
    startTimerHz(5);
}

SerumFinderAudioProcessorEditor::~SerumFinderAudioProcessorEditor()
{
    stopTimer();
    resultsListBox.setModel(nullptr);
}

void SerumFinderAudioProcessorEditor::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark);

    // Header bar
    g.setColour(kPanelBg);
    g.fillRect(0, 0, getWidth(), 48);

    if (activeTab == ActiveTab::Search)
    {
        auto dropZone = juce::Rectangle<float>(14.0f, 58.0f, static_cast<float>(getWidth() - 28), 86.0f);
        g.setColour(isDragOver ? kRowSelected : kPanelBg);
        g.fillRoundedRectangle(dropZone, 8.0f);
        g.setColour(isDragOver ? kAccent : juce::Colour(0xff30363d));
        g.drawRoundedRectangle(dropZone, 8.0f, isDragOver ? 2.0f : 1.0f);

        g.setColour(kTextMain);
        g.setFont(juce::Font(juce::FontOptions(14.5f, juce::Font::bold)));
        g.drawText("Drag & Drop Reference Audio (.wav / .mp3 / .flac) Here",
                   dropZone.withTrimmedBottom(38).toNearestInt(), juce::Justification::centred);
    }
}

void SerumFinderAudioProcessorEditor::resized()
{
    auto area = getLocalBounds();
    auto header = area.removeFromTop(48).reduced(12, 8);
    titleLabel.setBounds(header.removeFromLeft(165));
    settingsTabBtn.setBounds(header.removeFromRight(145).reduced(2, 0));
    searchTabBtn.setBounds(header.removeFromRight(88).reduced(2, 0));
    statusLabel.setBounds(header.reduced(6, 0));

    auto content = area.reduced(14, 10);

    if (activeTab == ActiveTab::Search)
    {
        auto dropBox = content.removeFromTop(86);
        auto dropButtons = dropBox.removeFromBottom(38).reduced(14, 4);
        browseAudioBtn.setBounds(dropButtons.removeFromLeft(130).reduced(2, 0));
        if (audioProcessor.supportsTrackCapture())
            captureTrackBtn.setBounds(dropButtons.removeFromLeft(150).reduced(2, 0));
        stopPreviewBtn.setBounds(dropButtons.removeFromRight(110).reduced(2, 0));

        content.removeFromTop(8);
        auto filterRow = content.removeFromTop(28);
        synthFilterBox.setBounds(filterRow.removeFromLeft(130));
        filterRow.removeFromLeft(12);
        topKLabel.setBounds(filterRow.removeFromLeft(48));
        topKSlider.setBounds(filterRow.removeFromLeft(150));
        queryInfoLabel.setBounds(filterRow.reduced(8, 0));

        content.removeFromTop(8);
        resultsListBox.setBounds(content);
    }
    else
    {
        auto placePathRow = [&](juce::Label& lbl, juce::TextEditor& ed, juce::TextButton& btn) {
            auto row = content.removeFromTop(28);
            lbl.setBounds(row.removeFromLeft(205));
            btn.setBounds(row.removeFromRight(36).reduced(2, 0));
            ed.setBounds(row.reduced(2, 1));
            content.removeFromTop(8);
        };

        placePathRow(s1PluginLbl, s1PluginEdit, s1PluginBrowse);
        placePathRow(s2PluginLbl, s2PluginEdit, s2PluginBrowse);
        placePathRow(s1LibLbl, s1LibEdit, s1LibBrowse);
        placePathRow(s2LibLbl, s2LibEdit, s2LibBrowse);

        auto actionRow = content.removeFromTop(30);
        detectPathsBtn.setBounds(actionRow.removeFromLeft(140).reduced(2, 0));
        saveConfigBtn.setBounds(actionRow.removeFromLeft(105).reduced(2, 0));
        startIndexBtn.setBounds(actionRow.removeFromLeft(185).reduced(2, 0));
        stopIndexBtn.setBounds(actionRow.removeFromLeft(76).reduced(2, 0));

        content.removeFromTop(10);
        indexProgressBar.setBounds(content.removeFromTop(20));
        content.removeFromTop(6);
        indexStatsLabel.setBounds(content.removeFromTop(22));
        content.removeFromTop(6);
        indexLogBox.setBounds(content);
    }
}

void SerumFinderAudioProcessorEditor::switchTab(ActiveTab tab)
{
    activeTab = tab;
    const bool isSearch = (tab == ActiveTab::Search);

    juce::Component* searchComps[] = {
        &browseAudioBtn, &stopPreviewBtn,
        &synthFilterBox, &topKLabel, &topKSlider, &queryInfoLabel, &resultsListBox
    };
    for (auto* c : searchComps)
        c->setVisible(isSearch);
    captureTrackBtn.setVisible(isSearch && audioProcessor.supportsTrackCapture());

    juce::Component* settingsComps[] = {
        &s1PluginLbl, &s1PluginEdit, &s1PluginBrowse,
        &s2PluginLbl, &s2PluginEdit, &s2PluginBrowse,
        &s1LibLbl, &s1LibEdit, &s1LibBrowse,
        &s2LibLbl, &s2LibEdit, &s2LibBrowse,
        &detectPathsBtn, &saveConfigBtn, &startIndexBtn, &stopIndexBtn,
        &indexProgressBar, &indexStatsLabel, &indexLogBox
    };
    for (auto* c : settingsComps)
        c->setVisible(!isSearch);

    searchTabBtn.setColour(juce::TextButton::buttonColourId, isSearch ? juce::Colour(0xff0284c7) : kRowBg);
    settingsTabBtn.setColour(juce::TextButton::buttonColourId, !isSearch ? juce::Colour(0xff0284c7) : kRowBg);
    resized();
    repaint();
}

bool SerumFinderAudioProcessorEditor::isInterestedInFileDrag(const juce::StringArray& files)
{
    for (const auto& path : files)
        if (isSupportedAudioFile(juce::File(path)))
            return true;
    return false;
}

void SerumFinderAudioProcessorEditor::fileDragEnter(const juce::StringArray&, int, int)
{
    isDragOver = true;
    repaint();
}

void SerumFinderAudioProcessorEditor::fileDragExit(const juce::StringArray&)
{
    isDragOver = false;
    repaint();
}

void SerumFinderAudioProcessorEditor::filesDropped(const juce::StringArray& files, int, int)
{
    isDragOver = false;
    repaint();
    for (const auto& path : files)
    {
        juce::File f(path);
        if (isSupportedAudioFile(f))
        {
            switchTab(ActiveTab::Search);
            runSearchForFile(f);
            break;
        }
    }
}

int SerumFinderAudioProcessorEditor::getNumRows()
{
    return matches.size();
}

void SerumFinderAudioProcessorEditor::paintListBoxItem(int, juce::Graphics&, int, int, bool)
{
}

juce::Component* SerumFinderAudioProcessorEditor::refreshComponentForRow(
    int rowNumber, bool isRowSelected, juce::Component* existingComponentToUpdate)
{
    auto* rowComp = dynamic_cast<ResultRowComponent*>(existingComponentToUpdate);
    if (rowComp == nullptr)
        rowComp = new ResultRowComponent(*this);

    if (rowNumber >= 0 && rowNumber < matches.size())
        rowComp->update(rowNumber, matches.getReference(rowNumber), isRowSelected);
    return rowComp;
}

void SerumFinderAudioProcessorEditor::listBoxItemDoubleClicked(int row, const juce::MouseEvent&)
{
    playMatchAtRow(row);
}

void SerumFinderAudioProcessorEditor::playMatchAtRow(int row)
{
    if (row < 0 || row >= matches.size())
        return;
    const auto& m = matches.getReference(row);
    juce::File wav(m.previewWavPath);
    if (!audioProcessor.playPreviewFile(wav))
        queryInfoLabel.setText("Preview WAV missing: " + m.previewWavPath, juce::dontSendNotification);
    else
        queryInfoLabel.setText("Playing preview: " + m.presetName + " (" + juce::String(m.scorePct, 1) + "%)",
                               juce::dontSendNotification);
}

void SerumFinderAudioProcessorEditor::revealMatchAtRow(int row)
{
    if (row < 0 || row >= matches.size())
        return;
    auto path = matches.getReference(row).presetPath;
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, path] {
        if (safeThis != nullptr)
            safeThis->backend.revealFile(path);
    });
}

void SerumFinderAudioProcessorEditor::dragMatchAtRow(int row)
{
    if (isDraggingOut || row < 0 || row >= matches.size())
        return;
    auto path = matches.getReference(row).presetPath;
    auto name = matches.getReference(row).presetName;
    if (!juce::File(path).existsAsFile())
    {
        queryInfoLabel.setText("Preset file missing: " + path, juce::dontSendNotification);
        return;
    }

    isDraggingOut = true;
    queryInfoLabel.setText("Dragging preset into Serum: " + name, juce::dontSendNotification);
    performExternalDragDropOfFiles({ path }, false, this, [this] {
        isDraggingOut = false;
    });
}

void SerumFinderAudioProcessorEditor::timerCallback()
{
    tickCounter++;

    auto capState = audioProcessor.getCaptureState();
    if (capState == SerumFinderAudioProcessor::CaptureState::Capturing)
    {
        int pct = juce::roundToInt(audioProcessor.getCaptureProgress() * 100.0f);
        captureTrackBtn.setButtonText("Capturing " + juce::String(pct) + "%");
    }
    else if (capState == SerumFinderAudioProcessor::CaptureState::Ready)
    {
        captureTrackBtn.setButtonText("Capture Track (3s)");
        auto tempWav = juce::File::getSpecialLocation(juce::File::tempDirectory)
                           .getChildFile("serum_finder_capture.wav");
        if (audioProcessor.consumeCapturedAudioToWav(tempWav))
            runSearchForFile(tempWav);
    }
    else
    {
        captureTrackBtn.setButtonText("Capture Track (3s)");
    }

    if (isIndexing && (tickCounter % 3 == 0))
        pollIndexStatusAsync();
    else if (tickCounter % 25 == 0)
        updateBackendHealthAsync(false);
}

void SerumFinderAudioProcessorEditor::updateBackendHealthAsync(bool autoStartIfDown)
{
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, autoStartIfDown] {
        if (safeThis == nullptr)
            return;

        juce::var health;
        bool ok = safeThis->backend.checkHealth(health);
        if (!ok && autoStartIfDown)
            ok = safeThis->backend.ensureBackendStarted() && safeThis->backend.checkHealth(health);

        juce::MessageManager::callAsync([safeThis, ok, health] {
            if (safeThis == nullptr)
                return;
            if (!ok)
            {
                safeThis->statusLabel.setText("Backend offline (run server.py)", juce::dontSendNotification);
                safeThis->statusLabel.setColour(juce::Label::textColourId, juce::Colour(0xfff87171));
                return;
            }
            if (auto* obj = health.getDynamicObject())
            {
                int total = static_cast<int>(obj->getProperty("indexed_count"));
                int s1 = static_cast<int>(obj->getProperty("serum1_count"));
                int s2 = static_cast<int>(obj->getProperty("serum2_count"));
                bool indexing = static_cast<bool>(obj->getProperty("indexing"));
                safeThis->isIndexing = indexing;
                safeThis->statusLabel.setText(
                    "Online  •  Indexed: " + juce::String(total)
                        + " (S1: " + juce::String(s1) + ", S2: " + juce::String(s2) + ")",
                    juce::dontSendNotification);
                safeThis->statusLabel.setColour(juce::Label::textColourId, kAccentGreen);
            }
        });
    });
}

void SerumFinderAudioProcessorEditor::runSearchForFile(const juce::File& file)
{
    if (isSearching)
        return;

    // Client-side 20s duration guard to keep searches fast and bug-free
    if (auto reader = std::unique_ptr<juce::AudioFormatReader>(queryFormatManager.createReaderFor(file)))
    {
        if (reader->sampleRate > 0.0)
        {
            const double durSec = static_cast<double>(reader->lengthInSamples) / reader->sampleRate;
            if (durSec > 20.0)
            {
                queryInfoLabel.setColour(juce::Label::textColourId, juce::Colour(0xfffbbf24));
                queryInfoLabel.setText(
                    "Sample is too long (" + juce::String(durSec, 1)
                        + "s). Max allowed is 20s — please trim it to avoid bugs.",
                    juce::dontSendNotification);
                return;
            }
        }
    }

    isSearching = true;
    queryInfoLabel.setColour(juce::Label::textColourId, kTextMuted);
    const int topK = juce::roundToInt(topKSlider.getValue());
    const int filterId = synthFilterBox.getSelectedId();
    const juce::String synthFilter = (filterId == 2) ? "serum1" : (filterId == 3 ? "serum2" : "all");

    queryInfoLabel.setText("Analyzing dry timbre & searching: " + file.getFileName() + "...", juce::dontSendNotification);

    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, file, topK, synthFilter] {
        if (safeThis == nullptr)
            return;

        safeThis->backend.ensureBackendStarted();
        juce::Array<SearchMatch> results;
        int indexedTotal = 0;
        juce::String err;
        bool ok = safeThis->backend.searchAudioFile(file, topK, synthFilter, results, indexedTotal, err);

        juce::MessageManager::callAsync([safeThis, ok, results, indexedTotal, err, file] {
            if (safeThis == nullptr)
                return;
            safeThis->isSearching = false;
            if (!ok)
            {
                safeThis->queryInfoLabel.setColour(juce::Label::textColourId, juce::Colour(0xfff87171));
                safeThis->queryInfoLabel.setText("Search error: " + err, juce::dontSendNotification);
                return;
            }
            safeThis->queryInfoLabel.setColour(juce::Label::textColourId, kTextMuted);
            safeThis->matches = results;
            safeThis->resultsListBox.updateContent();
            safeThis->resultsListBox.repaint();
            if (results.isEmpty())
                safeThis->queryInfoLabel.setText("No matches (indexed presets: " + juce::String(indexedTotal)
                                                   + "). Index libraries in the second tab first.",
                                               juce::dontSendNotification);
            else
                safeThis->queryInfoLabel.setText("Top " + juce::String(results.size())
                                                   + " timbre matches for " + file.getFileName()
                                                   + " (drag :: Drag into Serum)",
                                               juce::dontSendNotification);
        });
    });
}

void SerumFinderAudioProcessorEditor::loadConfigAsync()
{
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis] {
        if (safeThis == nullptr)
            return;
        juce::var cfg;
        if (!safeThis->backend.getConfig(cfg))
            return;

        juce::MessageManager::callAsync([safeThis, cfg] {
            if (safeThis == nullptr)
                return;
            if (auto* obj = cfg.getDynamicObject())
            {
                safeThis->s1PluginEdit.setText(obj->getProperty("serum1_plugin_path").toString(), false);
                safeThis->s2PluginEdit.setText(obj->getProperty("serum2_plugin_path").toString(), false);
                if (auto* libs = obj->getProperty("preset_libraries").getArray())
                {
                    for (const auto& item : *libs)
                    {
                        if (auto* lib = item.getDynamicObject())
                        {
                            auto synth = lib->getProperty("synth").toString();
                            auto path = lib->getProperty("path").toString();
                            if (synth == "serum1" && safeThis->s1LibEdit.isEmpty())
                                safeThis->s1LibEdit.setText(path, false);
                            else if (synth == "serum2" && safeThis->s2LibEdit.isEmpty())
                                safeThis->s2LibEdit.setText(path, false);
                        }
                    }
                }
            }
        });
    });
}

void SerumFinderAudioProcessorEditor::autoDetectPathsAsync()
{
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis] {
        if (safeThis == nullptr)
            return;
        juce::var detected;
        if (!safeThis->backend.detectPaths(detected))
            return;

        juce::MessageManager::callAsync([safeThis, detected] {
            if (safeThis == nullptr)
                return;
            if (auto* obj = detected.getDynamicObject())
            {
                auto s1p = obj->getProperty("serum1_plugin_path").toString();
                auto s2p = obj->getProperty("serum2_plugin_path").toString();
                if (s1p.isNotEmpty()) safeThis->s1PluginEdit.setText(s1p, false);
                if (s2p.isNotEmpty()) safeThis->s2PluginEdit.setText(s2p, false);
                if (auto* libs = obj->getProperty("preset_libraries").getArray())
                {
                    for (const auto& item : *libs)
                    {
                        if (auto* lib = item.getDynamicObject())
                        {
                            auto synth = lib->getProperty("synth").toString();
                            auto path = lib->getProperty("path").toString();
                            if (synth == "serum1") safeThis->s1LibEdit.setText(path, false);
                            if (synth == "serum2") safeThis->s2LibEdit.setText(path, false);
                        }
                    }
                }
                safeThis->indexStatsLabel.setText("Auto-detected local paths. Click Save Paths.", juce::dontSendNotification);
            }
        });
    });
}

void SerumFinderAudioProcessorEditor::saveConfigAsync()
{
    auto* root = new juce::DynamicObject();
    root->setProperty("serum1_plugin_path", s1PluginEdit.getText().trim());
    root->setProperty("serum2_plugin_path", s2PluginEdit.getText().trim());

    juce::Array<juce::var> libs;
    if (s1LibEdit.getText().trim().isNotEmpty())
    {
        auto* l1 = new juce::DynamicObject();
        l1->setProperty("name", "Serum 1 Presets");
        l1->setProperty("synth", "serum1");
        l1->setProperty("path", s1LibEdit.getText().trim());
        l1->setProperty("enabled", true);
        libs.add(juce::var(l1));
    }
    if (s2LibEdit.getText().trim().isNotEmpty())
    {
        auto* l2 = new juce::DynamicObject();
        l2->setProperty("name", "Serum 2 Presets");
        l2->setProperty("synth", "serum2");
        l2->setProperty("path", s2LibEdit.getText().trim());
        l2->setProperty("enabled", true);
        libs.add(juce::var(l2));
    }
    root->setProperty("preset_libraries", libs);

    juce::var payload(root);
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, payload] {
        if (safeThis == nullptr)
            return;
        juce::String err;
        bool ok = safeThis->backend.saveConfig(payload, err);
        juce::MessageManager::callAsync([safeThis, ok, err] {
            if (safeThis == nullptr)
                return;
            safeThis->indexStatsLabel.setText(ok ? "Saved config.json." : ("Save failed: " + err),
                                              juce::dontSendNotification);
        });
    });
}

void SerumFinderAudioProcessorEditor::startIndexingAsync()
{
    saveConfigAsync();
    isIndexing = true;
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis] {
        if (safeThis == nullptr)
            return;
        juce::String err;
        safeThis->backend.startIndexing(false, err);
        juce::MessageManager::callAsync([safeThis] {
            if (safeThis != nullptr)
                safeThis->pollIndexStatusAsync();
        });
    });
}

void SerumFinderAudioProcessorEditor::stopIndexingAsync()
{
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis] {
        if (safeThis == nullptr)
            return;
        juce::String err;
        safeThis->backend.stopIndexing(err);
    });
}

void SerumFinderAudioProcessorEditor::pollIndexStatusAsync()
{
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis] {
        if (safeThis == nullptr)
            return;
        juce::var status;
        if (!safeThis->backend.getIndexStatus(status))
            return;

        juce::MessageManager::callAsync([safeThis, status] {
            if (safeThis == nullptr)
                return;
            if (auto* obj = status.getDynamicObject())
            {
                bool running = static_cast<bool>(obj->getProperty("running"));
                int total = static_cast<int>(obj->getProperty("total"));
                int indexed = static_cast<int>(obj->getProperty("indexed"));
                int rendered = static_cast<int>(obj->getProperty("rendered"));
                int failed = static_cast<int>(obj->getProperty("failed"));
                auto cur = obj->getProperty("current_preset").toString();

                safeThis->isIndexing = running;
                safeThis->indexProgressValue = total > 0 ? static_cast<double>(indexed + failed) / static_cast<double>(total) : 0.0;

                safeThis->indexStatsLabel.setText(
                    (running ? "Indexing: " + cur + "  |  " : "Idle  |  ")
                        + "Indexed: " + juce::String(indexed)
                        + " / " + juce::String(total)
                        + "  (Rendered: " + juce::String(rendered)
                        + ", Failed: " + juce::String(failed) + ")",
                    juce::dontSendNotification);

                if (auto* logs = obj->getProperty("logs").getArray())
                {
                    juce::String joined;
                    for (const auto& l : *logs)
                        joined += l.toString() + "\n";
                    safeThis->indexLogBox.setText(joined, false);
                    safeThis->indexLogBox.moveCaretToEnd();
                }

                if (!running)
                    safeThis->updateBackendHealthAsync(false);
            }
        });
    });
}

void SerumFinderAudioProcessorEditor::browseForFile(juce::TextEditor& target, const juce::String& title, const juce::String& patterns)
{
    fileChooser = std::make_unique<juce::FileChooser>(title, juce::File(target.getText()), patterns);
    fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                             [&target](const juce::FileChooser& fc) {
                                 auto res = fc.getResult();
                                 if (res.exists())
                                     target.setText(res.getFullPathName(), false);
                             });
}

void SerumFinderAudioProcessorEditor::browseForFolder(juce::TextEditor& target, const juce::String& title)
{
    fileChooser = std::make_unique<juce::FileChooser>(title, juce::File(target.getText()), "*");
    fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                             [&target](const juce::FileChooser& fc) {
                                 auto res = fc.getResult();
                                 if (res.exists())
                                     target.setText(res.getFullPathName(), false);
                             });
}
