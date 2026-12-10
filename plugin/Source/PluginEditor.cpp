#include "PluginEditor.h"
#include "LibraryFolderScan.h"
#include "ResultTrash.h"
#include "SFLogo.h"
#include <algorithm>
#include <cmath>
#include <map>

namespace
{
// Process-wide palette shared by every open editor. The saved preference is read when the
// first editor opens (not at DLL load: no file I/O during static initialisation).
sf::Palette gPal = sf::makeDarkPalette();

namespace
{
juce::Array<SerumFinderAudioProcessorEditor*>& liveEditors()
{
    static juce::Array<SerumFinderAudioProcessorEditor*> editors;  // message thread only
    return editors;
}
} // namespace

#define kBgDark      (gPal.bg)
#define kPanelBg     (gPal.surface)
#define kRowBg       (gPal.surfaceAlt)
#define kRowSelected (gPal.surface.interpolatedWith(gPal.accent, 0.10f))
#define kAccent      (gPal.accent)
#define kSecondary   (gPal.secondary)
#define kTextMain    (gPal.text)
#define kTextMuted   (gPal.muted)

constexpr int kHeaderHeight = 40;
constexpr int kTabHeight = 28;
constexpr int kStatusHeight = 24;
constexpr int kPanelInset = 10;
constexpr int kGap = 6;
constexpr int kTitleHeight = 26;
constexpr int kWaveHeight = 64;
constexpr int kToolsHeight = 30;
constexpr int kCaptureRowHeight = 26;
constexpr int kHintHeight = 20;
constexpr int kFilterHeight = 30;
constexpr int kQueryHeight = 24;
constexpr int kSourceWidth = 66;
constexpr int kScoreWidth = 68;
constexpr int kRankWidth = 30;
constexpr int kPlayWidth = 34;
constexpr int kFeedbackWidth = 52;
constexpr int kFolderWidth = 58;
constexpr int kDragWidth = 58;
constexpr int kActionsWidth = kFeedbackWidth + kFolderWidth + kDragWidth;

#if JUCE_WINDOWS
constexpr auto kTrashName = "Recycle Bin";
#else
constexpr auto kTrashName = "Trash";
#endif

bool isPrimaryResultClick(const juce::MouseEvent& e)
{
    return e.mods.isLeftButtonDown() && !e.mods.isPopupMenu();
}

template <typename ButtonType>
class ResultButton : public ButtonType
{
public:
    using ButtonType::ButtonType;

    void mouseDown(const juce::MouseEvent& e) override
    {
        primaryDown = isPrimaryResultClick(e);
        if (primaryDown)
            ButtonType::mouseDown(e);
    }

    void mouseDrag(const juce::MouseEvent& e) override
    {
        if (primaryDown && isPrimaryResultClick(e))
            ButtonType::mouseDrag(e);
    }

    void mouseUp(const juce::MouseEvent& e) override
    {
        if (primaryDown)
        {
            primaryDown = false;
            ButtonType::mouseUp(e);
        }
    }

private:
    bool primaryDown { false };
};


void drawSource(juce::Graphics& g, juce::Rectangle<int> bounds, bool sample)
{
    g.setColour(kTextMuted);
    g.setFont(sf::font(11.5f));
    g.drawText(sample ? "Sample" : "Preset", bounds, juce::Justification::centred);
}

struct ResultColumns
{
    explicit ResultColumns(juce::Rectangle<int> bounds)
    {
        bounds = bounds.reduced(4, 0);
        rank = bounds.removeFromLeft(kRankWidth);
        play = bounds.removeFromLeft(kPlayWidth);
        drag = bounds.removeFromRight(kDragWidth);
        folder = bounds.removeFromRight(kFolderWidth);
        feedback = bounds.removeFromRight(kFeedbackWidth);
        score = bounds.removeFromRight(kScoreWidth);
        source = bounds.removeFromRight(kSourceWidth);
        name = bounds.reduced(8, 0);
    }

    juce::Rectangle<int> rank, play, name, source, score, feedback, folder, drag;
};

class ResultsHeader : public juce::Component
{
public:
    explicit ResultsHeader(juce::ListBox& listRef) : list(listRef)
    {
        setInterceptsMouseClicks(false, false);
        setSize(1, 23);
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(kPanelBg);
        g.setColour(gPal.border);
        g.fillRect(getLocalBounds().removeFromBottom(1));
        const ResultColumns col(getLocalBounds().withWidth(list.getViewport()->getMaximumVisibleWidth()));
        g.setColour(kTextMuted);
        g.setFont(sf::font(11.0f));
        g.drawText("#", col.rank, juce::Justification::centred);
        g.drawText("Match", col.name, juce::Justification::centredLeft);
        g.drawText("Source", col.source, juce::Justification::centred);
        g.drawText("Score", col.score.reduced(6, 0), juce::Justification::centredRight);
        g.drawText("Actions", col.feedback.withWidth(kActionsWidth), juce::Justification::centred);
    }

private:
    juce::ListBox& list;
};

void drawDetoxMark(juce::Graphics& g, juce::Rectangle<float> bounds)
{
    sf::Logo::drawAppIcon(g, bounds);
}

constexpr double kDefaultSelectionSec = 2.0;
constexpr double kMinSelectionSec = 0.5;
constexpr double kMaxSelectionSec = 20.0;
constexpr double kLongAudioHintThresholdSec = 60.0;

bool isPresetFile(const juce::File& f)
{
    const auto ext = f.getFileExtension().toLowerCase();
    return ext == ".serumpreset" || ext == ".fxp";
}

bool isSupportedAudioFile(const juce::File& f)
{
    auto ext = f.getFileExtension().toLowerCase();
    return ext == ".wav" || ext == ".mp3" || ext == ".flac" || ext == ".aif" || ext == ".aiff" || ext == ".ogg";
}

juce::String formatTimeSec(double sec, bool useMinutes)
{
    const double clamped = juce::jmax(0.0, sec);
    if (!useMinutes)
        return juce::String(clamped, 2) + "s";

    const int totalTenths = juce::roundToInt(clamped * 10.0);
    const int mins = totalTenths / 600;
    const int remTenths = totalTenths % 600;
    const int secs = remTenths / 10;
    const int tenths = remTenths % 10;
    return juce::String(mins) + ":" + juce::String(secs).paddedLeft('0', 2) + "." + juce::String(tenths);
}

juce::String formatTimeRange(double startSec, double endSec, double totalSec)
{
    const bool useMin = totalSec >= 60.0;
    const double len = juce::jmax(0.0, endSec - startSec);
    return formatTimeSec(startSec, useMin) + " - " + formatTimeSec(endSec, useMin)
           + " (" + juce::String(len, 2) + "s)";
}

std::vector<float> readWaveformPeaks(juce::AudioFormatReader& reader)
{
    constexpr int numBars = 192;
    const auto totalSamples = reader.lengthInSamples;
    const auto step = juce::jmax<juce::int64>(1, totalSamples / numBars);
    const auto chunkSize = static_cast<int>(juce::jmin<juce::int64>(step, 1024));
    juce::AudioBuffer<float> tmpBuf(1, chunkSize);
    std::vector<float> peaks;
    peaks.reserve(numBars);
    for (int b = 0; b < numBars; ++b)
    {
        const auto startSample = static_cast<juce::int64>(b) * step;
        if (startSample >= totalSamples)
            break;
        const auto toRead = static_cast<int>(juce::jmin<juce::int64>(chunkSize, totalSamples - startSample));
        reader.read(&tmpBuf, 0, toRead, startSample, true, false);
        const auto peak = tmpBuf.getMagnitude(0, 0, toRead);
        peaks.push_back(juce::jlimit(0.0f, 1.0f, peak));
    }
    return peaks;
}
} // namespace

class SerumFinderAudioProcessorEditor::ResultRowComponent : public juce::Component,
                                                            public juce::SettableTooltipClient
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
            const bool active = isEnabled() && isHovered;
            g.setColour(active ? kRowSelected : kRowBg);
            g.fillRect(b);
            g.setColour(active ? kAccent : gPal.border);
            g.drawRect(b, 1.0f);
            g.setColour(!isEnabled() ? gPal.faint : active ? kAccent : kTextMain);
            g.setFont(sf::font(11.5f, true));
            g.drawText(":: Drag", getLocalBounds(), juce::Justification::centred);
        }

        void mouseEnter(const juce::MouseEvent&) override { isHovered = true; repaint(); }
        void mouseExit(const juce::MouseEvent&) override { isHovered = false; repaint(); }

        void mouseDrag(const juce::MouseEvent& e) override
        {
            if (isPrimaryResultClick(e) && e.getDistanceFromDragStart() > 3)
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
        addAndMakeVisible(playPauseBtn);
        addAndMakeVisible(folderBtn);
        addAndMakeVisible(dragHandle);
        addAndMakeVisible(feedbackBtn);
        feedbackBtn.setMouseClickGrabsKeyboardFocus(false);
        feedbackBtn.addMouseListener(this, false);
        feedbackBtn.onClick = [this] {
            if (owner.uiState->historyView)
            {
                owner.openHistoryRow(rowIndex);
                return;
            }
            owner.showResultMenu(currentMatch, generation, juce::PopupMenu::Options().withTargetComponent(&feedbackBtn));
        };
        playPauseBtn.addMouseListener(this, false);
        folderBtn.addMouseListener(this, false);
        dragHandle.addMouseListener(this, false);

        playPauseBtn.onClick = [this] { owner.playMatchAtRow(rowIndex); };
        folderBtn.onClick = [this] { owner.revealMatchAtRow(rowIndex); };
    }

    void update(int row, const SearchMatch& match, bool selected)
    {
        rowIndex = row;
        currentMatch = match;
        generation = owner.uiState->searchGeneration;
        isSelected = selected;
        playPauseBtn.setPlaying(owner.isPathCurrentlyPlaying(match.auditionPath()));
        playPauseBtn.setEnabled(!owner.standaloneCapture || !owner.captureInProgress());
        folderBtn.setEnabled(!owner.captureInProgress());
        feedbackBtn.setEnabled(!owner.captureInProgress());
        dragHandle.setEnabled(!owner.captureInProgress());
        const juce::String ratingText = match.rating < 0 ? "Bad match" : match.rating > 0 ? "Good match" : "Not rated";
        const bool history = owner.uiState->historyView;
        feedbackBtn.setButtonText(history ? "Open" : match.rating < 0 ? "Bad" : match.rating > 0 ? "Good" : "Rate");
        feedbackBtn.setTitle(history ? "Search with this reference" : "Result feedback: " + ratingText);
        feedbackBtn.setTooltip(history ? "Open in Search and search with this reference"
                                       : "Result feedback: " + ratingText + " — open result actions");
        juce::String tip = match.presetName + "\n" + match.path;
        if (match.alsoInText.isNotEmpty())
            tip += "\nAlso in: " + match.alsoInText;
        setTooltip(tip);
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        auto bounds = getLocalBounds();
        g.fillAll(isSelected ? kRowSelected : (isMouseOver(true) ? kRowBg : (rowIndex % 2 == 0 ? kBgDark : kPanelBg)));
        g.setColour(gPal.border);
        g.fillRect(bounds.removeFromBottom(1));
        if (isSelected)
        {
            g.setColour(kAccent);
            g.fillRect(bounds.withWidth(2));
        }

        const ResultColumns col(bounds);
        const int rankNum = currentMatch.rank > 0 ? currentMatch.rank : (rowIndex + 1);
        g.setColour(kTextMuted);
        g.setFont(sf::font(11.5f));
        g.drawText(juce::String(rankNum), col.rank, juce::Justification::centred);
        drawSource(g, col.source, currentMatch.isSample());

        auto scoreArea = col.score.reduced(6, 6);
        const float pctFrac = juce::jlimit(0.0f, 1.0f, static_cast<float>(currentMatch.scorePct / 100.0));
        auto bar = scoreArea.removeFromBottom(1).toFloat();
        g.setColour(gPal.border);
        g.fillRect(bar);
        g.setColour(kSecondary);
        g.fillRect(bar.withWidth(bar.getWidth() * pctFrac));
        g.setFont(sf::font(12.5f, true));
        g.drawText(currentMatch.scorePct <= -2.0 ? juce::String("ref")
                   : currentMatch.scorePct < 0.0 ? juce::String("fav") : juce::String(currentMatch.scorePct, 1) + "%",
                   scoreArea, juce::Justification::centredRight);

        auto textArea = col.name.reduced(0, 3);
        auto titleRow = textArea.removeFromTop(16);
        if (currentMatch.duplicateCount > 0)
        {
            const juce::String dupText = "+" + juce::String(currentMatch.duplicateCount);
            const auto font = sf::font(10.5f, true);
            const int width = juce::roundToInt(juce::GlyphArrangement::getStringWidth(font, dupText)) + 8;
            auto dupBounds = titleRow.removeFromRight(width);
            g.setColour(kAccent);
            g.setFont(font);
            g.drawText(dupText, dupBounds, juce::Justification::centred);
        }
        g.setColour(kTextMain);
        g.setFont(sf::font(13.0f, true));
        g.drawText(currentMatch.presetName, titleRow, juce::Justification::centredLeft, true);

        g.setColour(kTextMuted);
        g.setFont(sf::font(11.0f));
        const juce::String subText = currentMatch.alsoInText.isNotEmpty()
                                         ? ("also in: " + currentMatch.alsoInText + "  |  " + currentMatch.libraryName + "  |  " + currentMatch.path)
                                         : (currentMatch.libraryName + "  |  " + currentMatch.path);
        g.drawText(subText, textArea, juce::Justification::centredLeft, true);
    }

    void resized() override
    {
        const ResultColumns col(getLocalBounds());
        playPauseBtn.setBounds(col.play.reduced(2, 5));
        feedbackBtn.setBounds(col.feedback.reduced(2, 5));
        folderBtn.setBounds(col.folder.reduced(2, 5));
        dragHandle.setBounds(col.drag.reduced(2, 5));
    }

    void mouseEnter(const juce::MouseEvent&) override { repaint(); }
    void mouseExit(const juce::MouseEvent&) override { repaint(); }

    void mouseDown(const juce::MouseEvent& e) override
    {
        if (e.mods.isPopupMenu() && owner.uiState->historyView)
        {
            owner.openHistoryRow(rowIndex);
            return;
        }
        if (e.mods.isPopupMenu())
        {
            owner.showResultMenu(currentMatch, generation, juce::PopupMenu::Options().withTargetComponent(&owner)
                .withTargetScreenArea(juce::Rectangle<int>(1, 1).withPosition(e.getScreenPosition())));
            return;
        }
        if (e.originalComponent == this && isPrimaryResultClick(e))
        {
            owner.resultsListBox.selectRow(rowIndex);
            owner.resultsListBox.grabKeyboardFocus();
        }
    }

    void mouseDoubleClick(const juce::MouseEvent& e) override
    {
        if (e.originalComponent == this && isPrimaryResultClick(e))
            owner.playMatchAtRow(rowIndex);
    }

    void mouseDrag(const juce::MouseEvent& e) override
    {
        if (e.originalComponent == this && isPrimaryResultClick(e) && e.getDistanceFromDragStart() > 6)
            owner.dragMatchAtRow(rowIndex);
    }

private:
    SerumFinderAudioProcessorEditor& owner;
    int rowIndex { -1 };
    bool isSelected { false };
    SearchMatch currentMatch;
    juce::uint64 generation { 0 };

    ResultButton<PlayPauseButton> playPauseBtn;
    ResultButton<juce::TextButton> folderBtn { "Folder" };
    ResultButton<juce::TextButton> feedbackBtn { "Rate" };
    DragHandleComponent dragHandle;
};

class SerumFinderAudioProcessorEditor::LibraryRowComponent : public juce::Component,
                                                             public juce::SettableTooltipClient
{
public:
    explicit LibraryRowComponent(SerumFinderAudioProcessorEditor& ownerRef)
        : owner(ownerRef)
    {
        addAndMakeVisible(enabledToggle);
        addAndMakeVisible(removeBtn);

        enabledToggle.onClick = [this] { owner.toggleLibraryEnabled(rowIndex, enabledToggle.getToggleState()); };
        removeBtn.onClick = [this] { owner.removeLibraryAtRow(rowIndex); };
        enabledToggle.setTitle("Enable library root");
        removeBtn.setTooltip("Remove from the library after saving; files on disk are kept.");
        removeBtn.getProperties().set(sf::kRole, sf::kDanger);
    }

    void update(int row, const LibraryEntry& entry)
    {
        rowIndex = row;
        current = entry;
        enabledToggle.setToggleState(entry.enabled, juce::dontSendNotification);
        setTooltip(entry.path);
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        auto b = getLocalBounds();
        g.fillAll(rowIndex % 2 == 0 ? kBgDark : kPanelBg);
        g.setColour(gPal.border);
        g.fillRect(b.removeFromBottom(1));

        b.removeFromLeft(32);
        drawSource(g, b.removeFromLeft(kSourceWidth), current.source == "sample");
        auto textArea = b.withTrimmedRight(84).reduced(6, 2);
        g.setColour(current.enabled ? kTextMain : kTextMuted);
        g.setFont(sf::font(12.0f));
        g.drawText(current.name + "  |  " + current.path, textArea, juce::Justification::centredLeft, true);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(6, 4);
        enabledToggle.setBounds(area.removeFromLeft(26));
        removeBtn.setBounds(area.removeFromRight(76).reduced(1, 1));
    }

private:
    SerumFinderAudioProcessorEditor& owner;
    int rowIndex { -1 };
    LibraryEntry current;
    juce::ToggleButton enabledToggle;
    juce::TextButton removeBtn { "Remove" };
};

class SerumFinderAudioProcessorEditor::LibrariesListModel : public juce::ListBoxModel
{
public:
    explicit LibrariesListModel(SerumFinderAudioProcessorEditor& ownerRef)
        : owner(ownerRef)
    {
    }

    int getNumRows() override { return owner.libraries.size(); }
    void paintListBoxItem(int, juce::Graphics&, int, int, bool) override {}

    juce::Component* refreshComponentForRow(int rowNumber, bool, juce::Component* existingComponentToUpdate) override
    {
        if (rowNumber < 0 || rowNumber >= owner.libraries.size())
        {
            delete existingComponentToUpdate;
            return nullptr;
        }
        auto* rowComp = dynamic_cast<LibraryRowComponent*>(existingComponentToUpdate);
        if (rowComp == nullptr)
        {
            delete existingComponentToUpdate;
            rowComp = new LibraryRowComponent(owner);
        }
        rowComp->update(rowNumber, owner.libraries.getReference(rowNumber));
        return rowComp;
    }

private:
    SerumFinderAudioProcessorEditor& owner;
};

namespace
{
const juce::String kRepoUrl { "https://github.com/eternalyouthy/serum-finder" };
const juce::String kPorterUrl { "https://github.com/eternalyouthy" };
} // namespace

// Compact Sound Detox wordmark; clicking it opens the About panel.
class SerumFinderAudioProcessorEditor::BrandButton : public juce::Button
{
public:
    BrandButton() : juce::Button("About Sound Detox")
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        setTooltip("About Sound Detox");
    }

    void paintButton(juce::Graphics& g, bool highlighted, bool down) override
    {
        auto b = getLocalBounds().toFloat();
        if (highlighted || down)
        {
            g.setColour(gPal.surfaceAlt.withAlpha(down ? 1.0f : 0.8f));
            g.fillRect(b);
        }
        auto content = b.reduced(4.0f);
        drawDetoxMark(g, content.removeFromLeft(22.0f).withSizeKeepingCentre(20.0f, 20.0f));
        content.removeFromLeft(8.0f);
        g.setColour(kTextMain);
        g.setFont(sf::font(16.0f, true));
        g.drawText("Sound Detox", content, juce::Justification::centredLeft);
    }

    int preferredWidth() const { return 152; }
};

// Modal-style card drawn over the whole editor: version, credits, GitHub link.
class SerumFinderAudioProcessorEditor::AboutOverlay : public juce::Component
{
public:
    explicit AboutOverlay(SerumFinderAudioProcessorEditor& ownerRef) : owner(ownerRef)
    {
        setWantsKeyboardFocus(true);
        githubBtn.getProperties().set(sf::kRole, sf::kPrimary);
        githubBtn.onClick = [] { juce::URL(kRepoUrl).launchInDefaultBrowser(); };
        closeBtn.getProperties().set(sf::kRole, sf::kGhost);
        closeBtn.onClick = [this] { owner.showAbout(false); };
        addAndMakeVisible(githubBtn);
        addAndMakeVisible(closeBtn);
    }

    juce::Rectangle<int> cardBounds() const
    {
        return getLocalBounds().withSizeKeepingCentre(juce::jmin(464, getWidth() - 32), juce::jmin(436, getHeight() - 32));
    }

    void resized() override
    {
        auto buttons = cardBounds().reduced(24).removeFromBottom(34);
        closeBtn.setBounds(buttons.removeFromRight(90));
        buttons.removeFromRight(8);
        githubBtn.setBounds(buttons.removeFromRight(170));
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colours::black.withAlpha(gPal.dark ? 0.55f : 0.35f));

        auto card = cardBounds().toFloat();
        g.setColour(gPal.surface);
        g.fillRect(card);
        g.setColour(gPal.border);
        g.drawRect(card, 1.0f);

        auto r = card.reduced(24.0f);
        auto top = r.removeFromTop(44.0f);
        drawDetoxMark(g, top.removeFromLeft(44.0f));
        top.removeFromLeft(14.0f);
        g.setColour(gPal.text);
        g.setFont(sf::font(20.0f, true));
        g.drawText("Sound Detox", top.removeFromTop(24.0f).toNearestInt(), juce::Justification::centredLeft);
        g.setColour(gPal.muted);
        g.setFont(sf::font(13.0f));
        g.drawText("Version " + juce::String(JucePlugin_VersionString), top.toNearestInt(), juce::Justification::centredLeft);

        r.removeFromTop(18.0f);
        const float labelW = 92.0f;
        auto creditRow = [&](const juce::String& label, const juce::String& value, juce::Rectangle<float>* linkOut) {
            auto row = r.removeFromTop(22.0f);
            g.setColour(gPal.muted);
            g.setFont(sf::font(13.0f));
            g.drawText(label, row.removeFromLeft(labelW).toNearestInt(), juce::Justification::centredLeft);
            const auto font = sf::font(13.5f, true);
            g.setFont(font);
            g.setColour(linkOut != nullptr ? gPal.accent : gPal.text);
            g.drawText(value, row.toNearestInt(), juce::Justification::centredLeft);
            if (linkOut != nullptr)
            {
                const float w = juce::GlyphArrangement::getStringWidth(font, value);
                *linkOut = row.withWidth(w);
                if (porterHover)
                    g.fillRect(row.getX(), row.getCentreY() + 8.0f, w, 1.0f);
            }
        };
        creditRow("Fork by", "lil grass block", nullptr);
        creditRow("Idea", "iBenji", nullptr);
        creditRow("Built by", "Claude & Gemini", nullptr);
        creditRow("Port & upkeep", "eternalyouthy", &porterLink);

        r.removeFromTop(14.0f);
        g.setColour(gPal.border);
        g.fillRect(r.removeFromTop(1.0f));
        r.removeFromTop(12.0f);

        r.removeFromBottom(46.0f);  // buttons
        g.setColour(gPal.muted);
        g.setFont(sf::font(13.0f));
        g.drawFittedText("Search local samples and Serum presets from a single audio reference. "
                         "Audition the matches, then drag a sample into your DAW or a preset into Serum 2.\n\n"
                         "Manage folders and watch scan progress in Libraries & Indexer. "
                         "Audio search runs locally.\n\n"
                         "Based on the open-source Serum Finder project.",
                         r.toNearestInt(), juce::Justification::topLeft, 10, 1.0f);
    }

    void mouseMove(const juce::MouseEvent& e) override
    {
        const bool over = porterLink.contains(e.position);
        if (over != porterHover)
        {
            porterHover = over;
            setMouseCursor(over ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
            repaint();
        }
    }

    void mouseExit(const juce::MouseEvent&) override
    {
        porterHover = false;
        setMouseCursor(juce::MouseCursor::NormalCursor);
        repaint();
    }

    void mouseUp(const juce::MouseEvent& e) override
    {
        if (porterLink.contains(e.position))
            juce::URL(kPorterUrl).launchInDefaultBrowser();
        else if (!cardBounds().contains(e.getPosition()))
            owner.showAbout(false);  // click on the dimmed backdrop closes the panel
    }

    bool keyPressed(const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::escapeKey)
        {
            owner.showAbout(false);
            return true;
        }
        return false;
    }

private:
    SerumFinderAudioProcessorEditor& owner;
    juce::TextButton githubBtn { "Upstream on GitHub" };
    juce::TextButton closeBtn { "Close" };
    juce::Rectangle<float> porterLink;
    bool porterHover { false };
};

class SerumFinderAudioProcessorEditor::WaveformSelectorComponent : public juce::Component,
                                                                   public juce::SettableTooltipClient
{
public:
    explicit WaveformSelectorComponent(SerumFinderAudioProcessorEditor& ownerRef)
        : owner(ownerRef)
    {
        setOpaque(true);
        setTooltip("Click/drag inside selection to seek & listen. Drag top slider to move frame, side handles to resize (0.5s - 20s), or right-drag anywhere to select a new region.");
    }

    void setCaptureMode(bool busy)
    {
        if (busy)
        {
            dragMode = DragMode::None;
            hoverZone = HitZone::None;
            hoverX = -1.0f;
            setMouseCursor(juce::MouseCursor::NormalCursor);
        }
        setEnabled(!busy);
    }

    bool isDrawingNewSelection(double& outStart, double& outEnd, bool& outHasSpan, bool& outValid) const
    {
        if (dragMode != DragMode::RightSelect)
            return false;
        auto state = owner.uiState;
        const double dur = (state != nullptr) ? state->loadedSampleDurationSec : 0.0;
        const double minLen = juce::jmin(dur, kMinSelectionSec);
        const double len = juce::jmax(0.0, draftEndSec - draftStartSec);
        outStart = draftStartSec;
        outEnd = draftEndSec;
        outHasSpan = dragMovedEnough && (len > 1e-4);
        outValid = outHasSpan && (len >= minLen - 1e-4);
        return true;
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(owner.isDragOver ? kRowSelected : kPanelBg);
        const auto waveBox = waveBoxBounds();
        g.setColour(gPal.surfaceAlt);
        g.fillRect(waveBox);
        g.setColour(gPal.border);
        g.drawRect(waveBox, 1.0f);

        const auto track = trackBounds();
        if (track.getWidth() <= 4.0f)
            return;

        const auto state = owner.uiState;
        const bool recording = owner.captureInProgress();
        if (!recording && (state == nullptr || state->loadedSampleDurationSec <= 0.0))
            return;

        auto drawWaveformBars = [&](float hlX1, float hlX2, bool highlightRange, juce::Colour hlColour) {
            const auto& peaks = recording ? owner.capturePeaks : state->loadedWaveformPeaks;
            if (peaks.empty())
                return;

            const int nBars = static_cast<int>(peaks.size());
            const float barW = track.getWidth() / static_cast<float>(nBars);
            const float rectW = juce::jlimit(1.0f, 2.0f, barW * 0.4f);
            const float midY = track.getCentreY();
            const float halfH = juce::jmax(4.0f, track.getHeight() * 0.43f);

            juce::RectangleList<float> mutedBars;
            juce::RectangleList<float> selectedBars;
            for (int i = 0; i < nBars; ++i)
            {
                const float x = track.getX() + static_cast<float>(i) * barW;
                const float barMid = x + barW * 0.5f;
                const bool inSel = highlightRange && (barMid >= hlX1 && barMid <= hlX2);
                const float h = juce::jmax(2.0f, peaks[static_cast<size_t>(i)] * halfH * 2.0f);
                const juce::Rectangle<float> r(barMid - rectW * 0.5f, midY - h * 0.5f, rectW, h);
                if (inSel)
                    selectedBars.addWithoutMerging(r);
                else
                    mutedBars.addWithoutMerging(r);
            }

            if (!mutedBars.isEmpty())
            {
                g.setColour(gPal.muted.withAlpha(0.32f));
                g.fillRectList(mutedBars);
            }
            if (!selectedBars.isEmpty())
            {
                g.setColour(hlColour);
                g.fillRectList(selectedBars);
            }
        };

        if (recording)
        {
            const auto colour = owner.captureFinishing ? gPal.accent : gPal.danger;
            g.setColour(colour.withAlpha(0.35f));
            g.drawHorizontalLine(juce::roundToInt(track.getCentreY()), track.getX(), track.getRight());
            drawWaveformBars(track.getX(), track.getRight(), true, colour);
            return;
        }

        const double dur = state->loadedSampleDurationSec;
        const float railCy = 1.0f + (kTopRailH - 1.0f) * 0.5f;
        g.setColour(gPal.border.withAlpha(0.45f));
        g.fillRoundedRectangle(track.getX(), railCy - 1.5f, track.getWidth(), 3.0f, 1.5f);

        const bool isRightSelecting = (dragMode == DragMode::RightSelect);
        if (isRightSelecting)
        {
            const double minLen = juce::jmin(dur, kMinSelectionSec);
            const double draftLen = juce::jmax(0.0, draftEndSec - draftStartSec);
            const bool hasDraftSpan = dragMovedEnough && (draftLen > 1e-4);
            const bool draftValid = hasDraftSpan && (draftLen >= minLen - 1e-4);
            const float draftX1 = xForTime(draftStartSec, dur, track);
            const float draftX2 = xForTime(draftEndSec, dur, track);
            const juce::Colour draftCol = draftValid ? gPal.accent : gPal.warning;
            const auto draftRect = juce::Rectangle<float>(draftX1, track.getY(),
                                                          juce::jmax(1.5f, draftX2 - draftX1), track.getHeight());

            if (hasDraftSpan)
            {
                g.setColour(draftCol.withAlpha(0.18f));
                g.fillRect(draftRect);
            }

            drawWaveformBars(draftX1, draftX2, hasDraftSpan, draftCol);

            if (hasDraftSpan)
            {
                g.setColour(draftCol.withAlpha(0.95f));
                g.drawRect(draftRect, 1.5f);

                const juce::String badge = draftValid
                    ? formatTimeRange(draftStartSec, draftEndSec, dur)
                    : (formatTimeRange(draftStartSec, draftEndSec, dur) + "  (min " + juce::String(minLen, 1) + "s)");
                const auto font = sf::font(11.0f, true);
                const float tw = juce::GlyphArrangement::getStringWidth(font, badge) + 12.0f;
                const float targetCx = (draftX1 + draftX2) * 0.5f;
                const float cx = juce::jlimit(track.getX() + tw * 0.5f, track.getRight() - tw * 0.5f, targetCx);
                auto pill = juce::Rectangle<float>(cx - tw * 0.5f, track.getY() + 2.0f, tw, 17.0f);
                g.setColour(gPal.bg.withAlpha(0.88f));
                g.fillRoundedRectangle(pill, 1.0f);
                g.setColour(draftValid ? gPal.border : gPal.warning.withAlpha(0.8f));
                g.drawRoundedRectangle(pill, 1.0f, 1.0f);
                g.setColour(gPal.text);
                g.setFont(font);
                g.drawText(badge, pill.toNearestInt(), juce::Justification::centred);
            }
            else
            {
                const float ax = xForTime(dragAnchorTime, dur, track);
                g.setColour(gPal.accent.withAlpha(0.9f));
                g.fillRect(ax - 0.75f, track.getY(), 1.5f, track.getHeight());
            }
            return;
        }

        const double selStart = juce::jlimit(0.0, dur, state->selectionStartSec);
        const double selEnd = juce::jlimit(selStart, dur, state->selectionEndSec);
        const float selX1 = xForTime(selStart, dur, track);
        const float selX2 = juce::jmax(selX1 + 2.0f, xForTime(selEnd, dur, track));

        // Selected region background highlight
        auto selRect = juce::Rectangle<float>(selX1, track.getY(), selX2 - selX1, track.getHeight());
        g.setColour(gPal.secondary.withAlpha(0.10f));
        g.fillRect(selRect);

        // Waveform bars batched into two RectangleLists (brighter inside selected fragment)
        drawWaveformBars(selX1, selX2, true, gPal.secondary);

        // Selection frame + external grip handles (outer tabs stay distinct even on narrow fragments)
        const bool isSelectingNew = (dragMode == DragMode::ClickOrSelect && dragMovedEnough);
        const float lineAlpha = (dragMode == DragMode::ScrubPlayhead
                                 || dragMode == DragMode::MoveWindow
                                 || isSelectingNew
                                 || hoverZone == HitZone::Body
                                 || hoverZone == HitZone::TopHandle)
                                    ? 0.95f
                                    : 0.78f;
        g.setColour(gPal.accent.withAlpha(lineAlpha));
        g.drawRect(selRect, 1.0f);

        constexpr float handleW = 7.0f;
        auto leftHandle = juce::Rectangle<float>(selX1 - handleW, track.getY(), handleW, track.getHeight());
        auto rightHandle = juce::Rectangle<float>(selX2, track.getY(), handleW, track.getHeight());

        auto drawHandle = [&](juce::Rectangle<float> hr, bool active, bool leftSide) {
            g.setColour(active ? gPal.accent.brighter(0.18f) : gPal.accent);
            g.fillRect(hr.withSizeKeepingCentre(2.0f, hr.getHeight())
                         .translated(leftSide ? 1.5f : -1.5f, 0.0f));
        };

        drawHandle(leftHandle, dragMode == DragMode::ResizeLeft || hoverZone == HitZone::LeftHandle, true);
        drawHandle(rightHandle, dragMode == DragMode::ResizeRight || hoverZone == HitZone::RightHandle, false);

        // Top centered move handle (slides the whole window without resizing)
        const auto topHandle = topHandleBounds(selX1, selX2, track);
        const bool topActive = (dragMode == DragMode::MoveWindow || hoverZone == HitZone::TopHandle);
        const float stemX = juce::jlimit(selX1, selX2, topHandle.getCentreX());
        g.setColour(gPal.accent.withAlpha(0.85f));
        g.fillRect(stemX - 1.0f, topHandle.getBottom(), 2.0f, juce::jmax(0.0f, track.getY() - topHandle.getBottom()));

        g.setColour(topActive ? gPal.accent.brighter(0.18f) : gPal.accent);
        g.fillRect(topHandle);

        g.setColour(gPal.accentText);
        const float thCx = topHandle.getCentreX();
        const float thCy = topHandle.getCentreY();
        for (int dx : { -3, 0, 3 })
            g.fillRect(thCx + static_cast<float>(dx) - 0.5f, thCy - 2.5f, 1.0f, 5.0f);
        if (topHandle.getWidth() >= 30.0f)
        {
            const float axL = topHandle.getX() + 5.5f;
            const float axR = topHandle.getRight() - 5.5f;
            juce::Path arrows;
            arrows.startNewSubPath(axL + 2.5f, thCy - 2.2f);
            arrows.lineTo(axL, thCy);
            arrows.lineTo(axL + 2.5f, thCy + 2.2f);
            arrows.startNewSubPath(axR - 2.5f, thCy - 2.2f);
            arrows.lineTo(axR, thCy);
            arrows.lineTo(axR - 2.5f, thCy + 2.2f);
            g.strokePath(arrows, juce::PathStrokeType(1.3f, juce::PathStrokeType::mitered, juce::PathStrokeType::rounded));
        }

        // Subtle seek guide while hovering inside the selected fragment
        if (dragMode == DragMode::None && hoverZone == HitZone::Body
            && hoverX > selX1 + 1.0f && hoverX < selX2 - 1.0f)
        {
            g.setColour(gPal.text.withAlpha(0.28f));
            g.fillRect(hoverX - 0.5f, track.getY(), 1.0f, track.getHeight());
        }

        // Playhead inside selected fragment while auditioning or scrubbing
        const bool isPlayingLoaded = owner.isPathCurrentlyPlaying(state->loadedSampleFile.getFullPathName());
        if (dragMode == DragMode::ScrubPlayhead || isPlayingLoaded)
        {
            const double playTime = (dragMode == DragMode::ScrubPlayhead)
                                        ? juce::jlimit(selStart, selEnd, scrubTimeSec)
                                        : juce::jlimit(selStart, selEnd, owner.audioProcessor.getPreviewAbsolutePositionSec());
            const float px = xForTime(playTime, dur, track);
            g.setColour(gPal.success);
            g.fillRect(px - 1.0f, track.getY(), 2.0f, track.getHeight());
            juce::Path cap;
            cap.addTriangle(px - 4.0f, track.getY(), px + 4.0f, track.getY(), px, track.getY() + 5.0f);
            g.fillPath(cap);
        }

        // Live timestamp pill while dragging or scrubbing
        const bool showDragPill = (dragMode != DragMode::None)
                                  && (dragMode != DragMode::ClickOrSelect || dragMovedEnough);
        if (showDragPill)
        {
            const bool isScrub = (dragMode == DragMode::ScrubPlayhead);
            const juce::String badge = isScrub
                                           ? formatTimeSec(scrubTimeSec, dur >= 60.0)
                                           : formatTimeRange(selStart, selEnd, dur);
            const auto font = sf::font(11.0f, true);
            const float tw = juce::GlyphArrangement::getStringWidth(font, badge) + 12.0f;
            const float targetCx = isScrub ? xForTime(scrubTimeSec, dur, track) : (selX1 + selX2) * 0.5f;
            const float cx = juce::jlimit(track.getX() + tw * 0.5f, track.getRight() - tw * 0.5f, targetCx);
            auto pill = juce::Rectangle<float>(cx - tw * 0.5f, track.getY() + 2.0f, tw, 17.0f);
            g.setColour(gPal.bg.withAlpha(0.88f));
            g.fillRoundedRectangle(pill, 1.0f);
            g.setColour(gPal.border);
            g.drawRoundedRectangle(pill, 1.0f, 1.0f);
            g.setColour(gPal.text);
            g.setFont(font);
            g.drawText(badge, pill.toNearestInt(), juce::Justification::centred);
        }
    }

    void mouseMove(const juce::MouseEvent& e) override
    {
        const auto next = hitTestZone(e.position);
        const bool zoneChanged = (next != hoverZone);
        const bool xMovedInBody = (next == HitZone::Body && std::abs(e.position.x - hoverX) >= 1.0f);
        hoverZone = next;
        hoverX = e.position.x;
        if (zoneChanged)
            updateCursorForZone(hoverZone);
        if (zoneChanged || xMovedInBody)
            repaint();
    }

    void mouseExit(const juce::MouseEvent&) override
    {
        hoverX = -1.0f;
        if (dragMode == DragMode::None && hoverZone != HitZone::None)
        {
            hoverZone = HitZone::None;
            setMouseCursor(juce::MouseCursor::NormalCursor);
            repaint();
        }
    }

    void mouseDown(const juce::MouseEvent& e) override
    {
        auto state = owner.uiState;
        if (state == nullptr || state->loadedSampleDurationSec <= 0.0 || dragMode != DragMode::None)
            return;

        const bool isLeft = e.mods.isLeftButtonDown();
        const bool isRight = e.mods.isRightButtonDown();
        if (!isLeft && !isRight)
            return;

        const double dur = state->loadedSampleDurationSec;
        const auto track = trackBounds();
        dragOrigStart = juce::jlimit(0.0, dur, state->selectionStartSec);
        dragOrigEnd = juce::jlimit(dragOrigStart, dur, state->selectionEndSec);
        dragAnchorX = e.position.x;
        dragAnchorTime = timeForX(e.position.x, dur, track);
        dragMovedEnough = false;
        hoverX = e.position.x;

        if (isRight)
        {
            dragMode = DragMode::RightSelect;
            draftStartSec = dragAnchorTime;
            draftEndSec = dragAnchorTime;
            setMouseCursor(juce::MouseCursor::CrosshairCursor);
            repaint();
            owner.repaint(owner.getDropZoneTitleBounds());
            return;
        }

        switch (hitTestZone(e.position))
        {
            case HitZone::TopHandle:   dragMode = DragMode::MoveWindow; break;
            case HitZone::LeftHandle:  dragMode = DragMode::ResizeLeft; break;
            case HitZone::RightHandle: dragMode = DragMode::ResizeRight; break;
            case HitZone::Body:
                dragMode = DragMode::ScrubPlayhead;
                scrubTimeSec = juce::jlimit(dragOrigStart, dragOrigEnd, dragAnchorTime);
                lastScrubSeekMs = juce::Time::getMillisecondCounter();
                owner.seekAndPlayLoadedSample(scrubTimeSec);
                repaint();
                return;
            default:
                dragMode = DragMode::ClickOrSelect;
                break;
        }

        if (owner.isPathCurrentlyPlaying(state->loadedSampleFile.getFullPathName()))
        {
            owner.audioProcessor.stopPreview(false);
            state->currentlyPlayingPath.clear();
            owner.updatePlaybackIcons();
        }
        repaint();
    }

    void mouseDrag(const juce::MouseEvent& e) override
    {
        auto state = owner.uiState;
        if (state == nullptr || state->loadedSampleDurationSec <= 0.0 || dragMode == DragMode::None)
            return;

        const double dur = state->loadedSampleDurationSec;
        const auto track = trackBounds();
        const double t = timeForX(e.position.x, dur, track);

        if (dragMode == DragMode::ScrubPlayhead)
        {
            scrubTimeSec = juce::jlimit(dragOrigStart, dragOrigEnd, t);
            const juce::uint32 nowMs = juce::Time::getMillisecondCounter();
            if (nowMs - lastScrubSeekMs >= 70)
            {
                lastScrubSeekMs = nowMs;
                owner.seekAndPlayLoadedSample(scrubTimeSec);
            }
            repaint();
            return;
        }

        if (dragMode == DragMode::RightSelect)
        {
            if (!dragMovedEnough && (e.getDistanceFromDragStart() >= 2 || std::abs(e.position.x - dragAnchorX) >= 2.0f))
            {
                dragMovedEnough = true;
                if (owner.isPathCurrentlyPlaying(state->loadedSampleFile.getFullPathName()))
                {
                    owner.audioProcessor.stopPreview(false);
                    state->currentlyPlayingPath.clear();
                    owner.updatePlaybackIcons();
                }
            }
            if (dragMovedEnough)
                updateRightSelectDraft(e.position.x, dur, track);
            repaint();
            owner.repaint(owner.getDropZoneTitleBounds());
            return;
        }

        const double minLen = juce::jmin(dur, kMinSelectionSec);
        const double maxLen = juce::jmin(dur, kMaxSelectionSec);

        double newStart = state->selectionStartSec;
        double newEnd = state->selectionEndSec;

        if (dragMode == DragMode::MoveWindow)
        {
            const double winLen = juce::jlimit(minLen, maxLen, dragOrigEnd - dragOrigStart);
            const double dt = (track.getWidth() > 0.0f)
                                  ? (static_cast<double>(e.position.x - dragAnchorX) / static_cast<double>(track.getWidth())) * dur
                                  : 0.0;
            newStart = juce::jlimit(0.0, juce::jmax(0.0, dur - winLen), dragOrigStart + dt);
            newEnd = newStart + winLen;
        }
        else if (dragMode == DragMode::ResizeLeft)
        {
            newEnd = dragOrigEnd;
            const double lo = juce::jmax(0.0, dragOrigEnd - maxLen);
            const double hi = juce::jmax(0.0, dragOrigEnd - minLen);
            newStart = juce::jlimit(lo, hi, t);
        }
        else if (dragMode == DragMode::ResizeRight)
        {
            newStart = dragOrigStart;
            const double lo = juce::jmin(dur, dragOrigStart + minLen);
            const double hi = juce::jmin(dur, dragOrigStart + maxLen);
            newEnd = juce::jlimit(lo, hi, t);
        }
        else if (dragMode == DragMode::ClickOrSelect)
        {
            if (!dragMovedEnough && e.getDistanceFromDragStart() >= 4)
                dragMovedEnough = true;
            if (!dragMovedEnough)
                return;

            if (t >= dragAnchorTime)
            {
                newStart = dragAnchorTime;
                newEnd = juce::jlimit(juce::jmin(dur, newStart + minLen),
                                      juce::jmin(dur, newStart + maxLen),
                                      t);
                if (newEnd - newStart < minLen)
                    newStart = juce::jmax(0.0, newEnd - minLen);
            }
            else
            {
                newEnd = dragAnchorTime;
                newStart = juce::jlimit(juce::jmax(0.0, newEnd - maxLen),
                                      juce::jmax(0.0, newEnd - minLen),
                                      t);
                if (newEnd - newStart < minLen)
                    newEnd = juce::jmin(dur, newStart + minLen);
            }
        }

        state->selectionStartSec = newStart;
        state->selectionEndSec = newEnd;
        repaint();
        owner.onSelectionChanged(false);
    }

    void mouseUp(const juce::MouseEvent& e) override
    {
        if (dragMode == DragMode::None)
            return;

        auto state = owner.uiState;
        if (dragMode == DragMode::RightSelect)
        {
            bool committed = false;
            if (state != nullptr && state->loadedSampleDurationSec > 0.0)
            {
                const double dur = state->loadedSampleDurationSec;
                const auto track = trackBounds();
                if (!dragMovedEnough && (e.getDistanceFromDragStart() >= 2 || std::abs(e.position.x - dragAnchorX) >= 2.0f))
                    dragMovedEnough = true;
                if (dragMovedEnough)
                    updateRightSelectDraft(e.position.x, dur, track);

                const double minLen = juce::jmin(dur, kMinSelectionSec);
                const double draftLen = juce::jmax(0.0, draftEndSec - draftStartSec);
                if (dragMovedEnough && draftLen >= (minLen - 1e-4))
                {
                    state->selectionStartSec = draftStartSec;
                    state->selectionEndSec = draftEndSec;
                    committed = (std::abs(state->selectionStartSec - dragOrigStart) > 1e-4
                                 || std::abs(state->selectionEndSec - dragOrigEnd) > 1e-4);
                }
                else
                {
                    // Accidental right-click or drag shorter than minLen -> restore previous selection
                    state->selectionStartSec = dragOrigStart;
                    state->selectionEndSec = dragOrigEnd;
                }
            }

            dragMode = DragMode::None;
            dragMovedEnough = false;
            hoverX = e.position.x;
            hoverZone = hitTestZone(e.position);
            updateCursorForZone(hoverZone);
            repaint();
            if (committed)
                owner.onSelectionChanged(true);
            else
                owner.repaint(owner.getDropZoneTitleBounds());
            return;
        }

        if (dragMode == DragMode::ScrubPlayhead)
        {
            if (state != nullptr && state->loadedSampleDurationSec > 0.0 && e.getDistanceFromDragStart() >= 3)
            {
                const double dur = state->loadedSampleDurationSec;
                const double t = timeForX(e.position.x, dur, trackBounds());
                scrubTimeSec = juce::jlimit(dragOrigStart, dragOrigEnd, t);
                owner.seekAndPlayLoadedSample(scrubTimeSec);
            }
            dragMode = DragMode::None;
            dragMovedEnough = false;
            hoverX = e.position.x;
            hoverZone = hitTestZone(e.position);
            updateCursorForZone(hoverZone);
            repaint();
            return;
        }

        if (state != nullptr && state->loadedSampleDurationSec > 0.0
            && dragMode == DragMode::ClickOrSelect && !dragMovedEnough)
        {
            const double dur = state->loadedSampleDurationSec;
            const double minLen = juce::jmin(dur, kMinSelectionSec);
            const double maxLen = juce::jmin(dur, kMaxSelectionSec);
            const double winLen = juce::jlimit(minLen, maxLen,
                                               (dragOrigEnd > dragOrigStart) ? (dragOrigEnd - dragOrigStart)
                                                                             : juce::jmin(dur, kDefaultSelectionSec));
            const double newStart = juce::jlimit(0.0, juce::jmax(0.0, dur - winLen), dragAnchorTime - winLen * 0.5);
            state->selectionStartSec = newStart;
            state->selectionEndSec = newStart + winLen;
        }

        const bool changed = state != nullptr
                             && (std::abs(state->selectionStartSec - dragOrigStart) > 1e-4
                                 || std::abs(state->selectionEndSec - dragOrigEnd) > 1e-4);
        dragMode = DragMode::None;
        dragMovedEnough = false;
        hoverX = e.position.x;
        hoverZone = hitTestZone(e.position);
        updateCursorForZone(hoverZone);
        repaint();
        if (changed)
            owner.onSelectionChanged(true);
    }

private:
    static constexpr float kTopRailH = 13.0f;

    enum class HitZone { None, TopHandle, LeftHandle, RightHandle, Body, Track };
    enum class DragMode { None, MoveWindow, ResizeLeft, ResizeRight, ScrubPlayhead, ClickOrSelect, RightSelect };

    juce::Rectangle<float> waveBoxBounds() const
    {
        return getLocalBounds().toFloat().withTrimmedTop(kTopRailH);
    }

    juce::Rectangle<float> trackBounds() const
    {
        return waveBoxBounds().reduced(9.0f, 3.0f);
    }

    static juce::Rectangle<float> topHandleBounds(float selX1, float selX2, const juce::Rectangle<float>& track)
    {
        const float maxW = juce::jmax(16.0f, track.getWidth());
        const float w = juce::jmin(maxW, juce::jlimit(34.0f, 54.0f, (selX2 - selX1) * 0.48f));
        const float cx = (selX1 + selX2) * 0.5f;
        const float x = juce::jlimit(track.getX(), juce::jmax(track.getX(), track.getRight() - w), cx - w * 0.5f);
        return { x, 1.0f, w, kTopRailH - 1.0f };
    }

    static float xForTime(double t, double dur, const juce::Rectangle<float>& track)
    {
        if (dur <= 0.0)
            return track.getX();
        return track.getX() + static_cast<float>(juce::jlimit(0.0, 1.0, t / dur)) * track.getWidth();
    }

    static double timeForX(float x, double dur, const juce::Rectangle<float>& track)
    {
        if (track.getWidth() <= 0.0f || dur <= 0.0)
            return 0.0;
        return juce::jlimit(0.0, dur, static_cast<double>((x - track.getX()) / track.getWidth()) * dur);
    }

    HitZone hitTestZone(juce::Point<float> pos) const
    {
        auto state = owner.uiState;
        if (state == nullptr || state->loadedSampleDurationSec <= 0.0)
            return HitZone::None;

        const double dur = state->loadedSampleDurationSec;
        const auto waveBox = waveBoxBounds();
        const auto track = trackBounds();
        const float x1 = xForTime(state->selectionStartSec, dur, track);
        const float x2 = xForTime(state->selectionEndSec, dur, track);

        if (topHandleBounds(x1, x2, track).expanded(4.0f, 2.0f).contains(pos))
            return HitZone::TopHandle;

        if (pos.y < waveBox.getY())
            return HitZone::None;

        const float x = pos.x;
        const float span = x2 - x1;

        if (span >= 16.0f)
        {
            if (x >= x1 - 11.0f && x <= x1 + 2.0f) return HitZone::LeftHandle;
            if (x >= x2 - 2.0f && x <= x2 + 11.0f)  return HitZone::RightHandle;
            if (x > x1 + 2.0f && x < x2 - 2.0f)     return HitZone::Body;
        }
        else
        {
            if (x >= x1 - 11.0f && x <= x1)         return HitZone::LeftHandle;
            if (x >= x2 && x <= x2 + 11.0f)         return HitZone::RightHandle;
            if (span >= 4.0f && x > x1 && x < x2)   return HitZone::Body;
        }

        if (waveBox.contains(pos))
            return HitZone::Track;
        return HitZone::None;
    }

    void updateCursorForZone(HitZone z)
    {
        switch (z)
        {
            case HitZone::TopHandle:   setMouseCursor(juce::MouseCursor::DraggingHandCursor); break;
            case HitZone::LeftHandle:
            case HitZone::RightHandle: setMouseCursor(juce::MouseCursor::LeftRightResizeCursor); break;
            case HitZone::Body:        setMouseCursor(juce::MouseCursor::PointingHandCursor); break;
            case HitZone::Track:       setMouseCursor(juce::MouseCursor::CrosshairCursor); break;
            default:                   setMouseCursor(juce::MouseCursor::NormalCursor); break;
        }
    }

    void updateRightSelectDraft(float x, double dur, const juce::Rectangle<float>& track)
    {
        const double t = timeForX(x, dur, track);
        const double maxLen = juce::jmin(dur, kMaxSelectionSec);
        if (t >= dragAnchorTime)
        {
            draftStartSec = dragAnchorTime;
            draftEndSec = juce::jmin(dur, juce::jmin(dragAnchorTime + maxLen, t));
        }
        else
        {
            draftEndSec = dragAnchorTime;
            draftStartSec = juce::jmax(0.0, juce::jmax(dragAnchorTime - maxLen, t));
        }
    }

    SerumFinderAudioProcessorEditor& owner;
    HitZone hoverZone { HitZone::None };
    DragMode dragMode { DragMode::None };
    float hoverX { -1.0f };
    double dragOrigStart { 0.0 };
    double dragOrigEnd { 0.0 };
    double draftStartSec { 0.0 };
    double draftEndSec { 0.0 };
    float dragAnchorX { 0.0f };
    double dragAnchorTime { 0.0 };
    double scrubTimeSec { 0.0 };
    juce::uint32 lastScrubSeekMs { 0 };
    bool dragMovedEnough { false };
};

SerumFinderAudioProcessorEditor::SerumFinderAudioProcessorEditor(SerumFinderAudioProcessor& p)
    : AudioProcessorEditor(&p), audioProcessor(p), uiState(p.getUiState()),
      captureUi(captureUiFor(uiState)), standaloneCapture(p.isStandaloneCapture())
{
    queryFormatManager.registerBasicFormats();
    static bool themePreferenceLoaded = false;
    if (!themePreferenceLoaded)
    {
        themePreferenceLoaded = true;
        gPal = sf::makePalette(sf::loadThemePreference());
    }
    liveEditors().add(this);
    lookAndFeel.setTheme(gPal.theme);
    setLookAndFeel(&lookAndFeel);
    themeToggle.onClick = [this] { setTheme(sf::nextTheme(gPal.theme)); };
    addAndMakeVisible(themeToggle);
    // Must exist before setSize(): setSize() calls resized(), which lays out brandButton.
    brandButton = std::make_unique<BrandButton>();
    brandButton->onClick = [this] { showAbout(true); };
    addAndMakeVisible(*brandButton);
#if JUCE_WINDOWS
    if (standaloneCapture)
    {
        pinButton.setMouseClickGrabsKeyboardFocus(false);
        pinButton.setTitle("Always on top");
        pinButton.setTooltip("Keep the Sound Detox window above other windows");
        pinButton.onClick = [this] {
            if (auto* window = getTopLevelComponent(); window != this && window->isOnDesktop())
            {
                window->setAlwaysOnTop(!window->isAlwaysOnTop());
                pinButton.setToggleState(window->isAlwaysOnTop(), juce::dontSendNotification);
            }
        };
        addAndMakeVisible(pinButton);
    }
#endif
    setSize(juce::jlimit(680, 2200, uiState->editorWidth), juce::jlimit(480, 1200, uiState->editorHeight));
    setResizable(true, true);
    setResizeLimits(680, 480, 2200, 1200);

    // Header

    statusLabel.setText(uiState->statusText, juce::dontSendNotification);
    statusLabel.setColour(juce::Label::textColourId, colourForTone(uiState->statusTone));
    statusLabel.setJustificationType(juce::Justification::centredLeft);
    statusLabel.setFont(sf::font(12.0f));
    addAndMakeVisible(statusLabel);
    scanStatusLabel.setFont(sf::font(12.0f));
    scanStatusLabel.setJustificationType(juce::Justification::centredRight);
    addChildComponent(scanStatusLabel);
    ongoingProgressBar.setPercentageDisplay(false);
    addChildComponent(ongoingProgressBar);

    searchTabBtn.onClick = [this] { switchTab(ActiveTab::Search); };
    settingsTabBtn.onClick = [this] { switchTab(ActiveTab::Settings); };
    historyTabBtn.onClick = [this] { switchTab(ActiveTab::History); };
    addAndMakeVisible(historyTabBtn);
    addAndMakeVisible(searchTabBtn);
    addAndMakeVisible(settingsTabBtn);

    // Search Controls
    recordButton.setMouseClickGrabsKeyboardFocus(false);
    recordButton.onClick = [this] { toggleCapture(); };
    addAndMakeVisible(recordButton);
    captureErrorLabel.setFont(sf::font(12.0f));
    captureErrorLabel.setJustificationType(juce::Justification::centredLeft);
    addChildComponent(captureErrorLabel);
#if JUCE_WINDOWS
    if (standaloneCapture)
    {
        endpointButton.setMouseClickGrabsKeyboardFocus(false);
        endpointButton.setTitle("Capture playback output");
        endpointButton.onClick = [this] { chooseCaptureEndpoint(); };
        addAndMakeVisible(endpointButton);
    }
#endif
    browseAudioBtn.onClick = [this] {
        fileChooser = std::make_unique<juce::FileChooser>(
            "Select Reference Audio Sample",
            juce::File::getSpecialLocation(juce::File::userDocumentsDirectory),
            "*.wav;*.mp3;*.flac;*.aif;*.aiff;*.ogg");
        fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                 [this](const juce::FileChooser& fc) {
                                     auto f = fc.getResult();
                                     if (f.existsAsFile())
                                         loadSampleFile(f, true);
                                 });
    };
    addAndMakeVisible(browseAudioBtn);

    inputPlayPauseBtn.onClick = [this] {
        if (!captureInProgress() && uiState->loadedSampleFile.existsAsFile())
        {
            const double startSec = uiState->loadedSampleDurationSec > 0.0 ? uiState->selectionStartSec : 0.0;
            const double endSec = uiState->loadedSampleDurationSec > 0.0 ? uiState->selectionEndSec : -1.0;
            juce::String label = uiState->loadedSampleFile.getFileName();
            if (endSec > startSec && uiState->loadedSampleDurationSec > 0.0)
                label += " [" + formatTimeRange(startSec, endSec, uiState->loadedSampleDurationSec) + "]";
            togglePlayFile(uiState->loadedSampleFile, label, startSec, endSec);
        }
    };
    inputPlayPauseBtn.setEnabled(false);
    addChildComponent(inputPlayPauseBtn);

    waveformSelector = std::make_unique<WaveformSelectorComponent>(*this);
    addChildComponent(*waveformSelector);

    longAudioHintLabel.setText(
        "Tip: Audio is over 1 min - stretch the plugin window wider to select your fragment more easily.",
        juce::dontSendNotification);
    longAudioHintLabel.setFont(sf::font(11.5f));
    longAudioHintLabel.setJustificationType(juce::Justification::centredLeft);
    longAudioHintLabel.setMinimumHorizontalScale(0.75f);
    addChildComponent(longAudioHintLabel);

    clearInputBtn.onClick = [this] { clearLoadedSample(); };
    clearInputBtn.setEnabled(false);
    addAndMakeVisible(clearInputBtn);
    refBackBtn.setTooltip("Previous reference");
    refForwardBtn.setTooltip("Next reference");
    refBackBtn.onClick = [this] { stepReferenceHistory(-1); };
    refForwardBtn.onClick = [this] { stepReferenceHistory(1); };
    addAndMakeVisible(refBackBtn);
    addAndMakeVisible(refForwardBtn);
    loadFavorites();
    favsToggle.setTooltip("Show your favorite results (right-click a result > Favorite)");
    favsToggle.onClick = [this] { setFavoritesView(favsToggle.getToggleState()); };
    addAndMakeVisible(favsToggle);

    volumeLabel.setFont(sf::font(12.0f));
    volumeLabel.setColour(juce::Label::textColourId, kTextMuted);
    addAndMakeVisible(volumeLabel);

    volumeSlider.setRange(0.0, 100.0, 1.0);
    volumeSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    volumeSlider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 44, 22);
    volumeSlider.setTextValueSuffix("%");
    const float initialPct = std::pow(juce::jlimit(0.0f, 1.0f, audioProcessor.getPreviewGain()), 1.0f / 1.5f) * 100.0f;
    volumeSlider.setValue(juce::roundToInt(initialPct), juce::dontSendNotification);
    volumeSlider.onValueChange = [this] {
        const float pct = static_cast<float>(volumeSlider.getValue());
        const float gain = std::pow(juce::jlimit(0.0f, 1.0f, pct / 100.0f), 1.5f);
        audioProcessor.setPreviewGain(gain);
    };
    addAndMakeVisible(volumeSlider);

    samplesToggle.onClick = presetsToggle.onClick = excludeArpsToggle.onClick = deepToggle.onClick = [this] { searchFiltersChanged(); };
    for (auto* toggle : { &samplesToggle, &presetsToggle, &excludeArpsToggle, &deepToggle })
        addAndMakeVisible(*toggle);
    excludeArpsToggle.setTooltip("Exclude arpeggiator presets. Does not affect samples.");
    deepToggle.setTooltip("Deep Match: re-render the best presets with the notes heard in your audio and re-rank them. Slower; presets only.");

    midiToggle.setTooltip("Mute the input and play the highlighted result with MIDI notes (repitched).");
    midiToggle.onClick = [this] {
        audioProcessor.setMidiMode(midiToggle.getToggleState());
        syncSamplerToSelection();
    };
    for (int n = 24; n <= 96; ++n)
        rootCombo.addItem(juce::MidiMessage::getMidiNoteName(n, true, true, 4), n + 1);
    rootCombo.setSelectedId(audioProcessor.getSamplerRoot() + 1, juce::dontSendNotification);
    rootCombo.setTooltip("Root note for samples: the key at which a sample plays at its original pitch. Presets use the note they were rendered at.");
    rootCombo.onChange = [this] {
        audioProcessor.setSamplerRoot(rootCombo.getSelectedId() - 1);
        syncSamplerToSelection();
    };
    midiToggle.setToggleState(audioProcessor.isMidiMode(), juce::dontSendNotification);
    addAndMakeVisible(midiToggle);
    addAndMakeVisible(rootCombo);

    topKLabel.setFont(sf::font(12.0f));
    topKLabel.setColour(juce::Label::textColourId, kTextMuted);
    addAndMakeVisible(topKLabel);

    topKSlider.setRange(1, 20, 1);
    topKSlider.setValue(juce::jlimit(1, 20, uiState->topK), juce::dontSendNotification);
    topKSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    topKSlider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 36, 22);
    topKSlider.onValueChange = [this] { uiState->topK = juce::roundToInt(topKSlider.getValue()); };
    addAndMakeVisible(topKSlider);

    searchNowBtn.getProperties().set(sf::kRole, sf::kPrimary);
    searchNowBtn.setEnabled(false);
    searchNowBtn.onClick = [this] {
        if (uiState->loadedSampleFile.existsAsFile() && uiState->loadedSampleValid)
            runSearchForFile(uiState->loadedSampleFile);
    };
    addAndMakeVisible(searchNowBtn);

    queryInfoLabel.setText(hasEnabledSource() ? uiState->queryInfoText
                                               : juce::String("No sources selected. Turn on Samples or Serum Presets."),
                           juce::dontSendNotification);
    queryInfoLabel.setColour(juce::Label::textColourId, colourForTone(uiState->queryInfoTone));
    addAndMakeVisible(queryInfoLabel);

    resultsListBox.setModel(this);
    resultsListBox.setRowHeight(36);
    resultsListBox.setHeaderComponent(std::make_unique<ResultsHeader>(resultsListBox));
    resultsListBox.setWantsKeyboardFocus(true);
    queryInfoLabel.setFont(sf::font(12.5f));
    addAndMakeVisible(resultsListBox);

    // Settings & Indexer Controls
    for (auto* lbl : { &s2PluginLbl, &libsHeaderLbl })
    {
        lbl->setFont(sf::font(13.0f, true));
        addChildComponent(*lbl);
    }
    s2PluginEdit.setFont(sf::font(13.0f));
    s2PluginEdit.setTitle("Serum 2 VST3 path");
    addChildComponent(s2PluginEdit);

#if JUCE_MAC
    s2PluginBrowse.onClick = [this] { browseForFile(s2PluginEdit, "Select Serum 2 VST3", "*.vst3"); };
#else
    s2PluginBrowse.onClick = [this] { browseForFolder(s2PluginEdit, "Select Serum 2 VST3 bundle"); };
#endif
    addChildComponent(s2PluginBrowse);

    addFolderBtn.onClick = [this] { addExistingFolderInteractive(); };
    createLibBtn.onClick = [this] { createNewFolderInteractive(); };
    detectPathsBtn.onClick = [this] { autoDetectPathsAsync(); };
    saveConfigBtn.onClick = [this] { saveConfigAsync(); };
    startIndexBtn.onClick = [this] { startIndexingAsync(); };
    stopIndexBtn.onClick = [this] { stopIndexingAsync(); };

    for (auto* btn : { &addFolderBtn, &createLibBtn, &detectPathsBtn, &saveConfigBtn, &startIndexBtn, &stopIndexBtn })
        addChildComponent(*btn);
    retryFailedToggle.setTooltip("Retry files that failed during previous indexing runs.");
    addChildComponent(retryFailedToggle);

    librariesModel = std::make_unique<LibrariesListModel>(*this);
    librariesListBox.setModel(librariesModel.get());
    librariesListBox.setRowHeight(32);
    addChildComponent(librariesListBox);

    addChildComponent(indexProgressBar);
    indexStatsLabel.setColour(juce::Label::textColourId, kTextMuted);
    indexStatsLabel.setText("Index idle.", juce::dontSendNotification);
    indexStatsLabel.setFont(sf::font(12.5f));
    addChildComponent(indexStatsLabel);

    indexLogBox.setFont(sf::font(12.0f));
    indexLogBox.setMultiLine(true);
    indexLogBox.setReadOnly(true);
    indexLogBox.setScrollbarsShown(true);
    addChildComponent(indexLogBox);

    for (auto* b : { &browseAudioBtn, &clearInputBtn, &refBackBtn, &refForwardBtn, &addFolderBtn, &createLibBtn, &detectPathsBtn, &saveConfigBtn })
        b->getProperties().set(sf::kRole, sf::kGhost);
    startIndexBtn.getProperties().set(sf::kRole, sf::kPrimary);
    stopIndexBtn.getProperties().set(sf::kRole, sf::kDanger);
    stopIndexBtn.setEnabled(false);
    applyThemeColours(gPal);
    sendLookAndFeelChange();  // slider text boxes were created before they had a parent with our look

    populateLocalDefaults();
    if (uiState->loadedSampleFile.existsAsFile()
        && uiState->loadedWaveformPeaks.empty()
        && uiState->loadedSampleError.isEmpty())
    {
        analyzeLoadedSampleFile(uiState->loadedSampleFile, false);
    }
    syncSearchControlsFromState();
    loadReferenceHistory();
    if (uiState->historyView)
        leaveHistoryView(true);
    switchTab(uiState->activeTab == 1 ? ActiveTab::Settings : ActiveTab::Search);
    refreshCapture();
    statusClickListener.onClick = [this] {
        if (!backendFailed)
            return;
        auto log = BackendClient::getLogFile();
        if (log.existsAsFile())
            log.revealToUser();
        else
            BackendClient::getAppDataDir().revealToUser();
    };
    statusLabel.addMouseListener(&statusClickListener, false);
    restartBackendBtn.getProperties().set(sf::kRole, sf::kDanger);
    restartBackendBtn.setTooltip("Force-restart the Sound Detox backend");
    restartBackendBtn.onClick = [this] { restartBackendAsync(); };
    addChildComponent(restartBackendBtn);
    updateBackendHealthAsync();
    loadConfigAsync();
    startTimerHz(30);
}

SerumFinderAudioProcessorEditor::~SerumFinderAudioProcessorEditor()
{
    alive->store(false, std::memory_order_release);
    trashConfirmation.reset();
    resultDialog.close();
    stopTimer();
    liveEditors().removeAllInstancesOf(this);
    resultsListBox.setModel(nullptr);
    librariesListBox.setModel(nullptr);
    setLookAndFeel(nullptr);
}

#if JUCE_WINDOWS
void SerumFinderAudioProcessorEditor::parentHierarchyChanged()
{
    AudioProcessorEditor::parentHierarchyChanged();
    auto* window = getTopLevelComponent();
    pinButton.setToggleState(standaloneCapture && window != this && window->isAlwaysOnTop(),
                             juce::dontSendNotification);
}
#endif

void SerumFinderAudioProcessorEditor::showAbout(bool shouldShow)
{
    if (!shouldShow)
    {
        // Deferred: this is usually called from inside the overlay's own click handler.
        juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
        juce::MessageManager::callAsync([safeThis] {
            if (safeThis != nullptr)
                safeThis->aboutOverlay.reset();
        });
        return;
    }
    if (aboutOverlay == nullptr)
    {
        aboutOverlay = std::make_unique<AboutOverlay>(*this);
        addAndMakeVisible(*aboutOverlay);
    }
    aboutOverlay->setBounds(getLocalBounds());
    aboutOverlay->toFront(true);
    aboutOverlay->grabKeyboardFocus();
}

void SerumFinderAudioProcessorEditor::setTheme(sf::Theme theme)
{
    const sf::Palette oldPal = gPal;
    gPal = sf::makePalette(theme);
    sf::saveThemePreference(theme);
    // gPal is shared, so every open Serum Finder window must switch together
    for (auto* ed : liveEditors())
        ed->refreshTheme(oldPal);
}

void SerumFinderAudioProcessorEditor::refreshTheme(const sf::Palette& oldPal)
{
    lookAndFeel.setTheme(gPal.theme);
    applyThemeColours(oldPal);
    sendLookAndFeelChange();
    resultsListBox.updateContent();
    librariesListBox.updateContent();
    repaintAll(*this);
}

void SerumFinderAudioProcessorEditor::repaintAll(juce::Component& c)
{
    c.repaint();
    for (auto* child : c.getChildren())
        repaintAll(*child);
}

void SerumFinderAudioProcessorEditor::applyThemeColours(const sf::Palette& oldPal)
{
    // Keep the meaning of status colours (online / error / warning) across a theme switch
    for (auto* l : { &statusLabel, &volumeLabel, &topKLabel, &queryInfoLabel, &indexStatsLabel })
    {
        const auto cur = l->findColour(juce::Label::textColourId);
        juce::Colour next = kTextMuted;
        if (cur == oldPal.success)      next = gPal.success;
        else if (cur == oldPal.danger)  next = gPal.danger;
        else if (cur == oldPal.warning) next = gPal.warning;
        l->setColour(juce::Label::textColourId, next);
    }
    for (auto* l : { &s2PluginLbl, &libsHeaderLbl })
        l->setColour(juce::Label::textColourId, kTextMain);
    longAudioHintLabel.setColour(juce::Label::textColourId, gPal.accent);
    captureErrorLabel.setColour(juce::Label::textColourId, gPal.warning);
    scanStatusLabel.setColour(juce::Label::textColourId, kTextMuted);
    s2PluginEdit.setTextToShowWhenEmpty("Optional for sample-only libraries", kTextMuted);
}

bool SerumFinderAudioProcessorEditor::shouldShowLongAudioHint() const
{
    return !captureInProgress() && uiState != nullptr
           && uiState->activeTab == 0
           && uiState->loadedSampleFile.existsAsFile()
           && uiState->loadedSampleValid
           && uiState->loadedSampleDurationSec > kLongAudioHintThresholdSec;
}

juce::Rectangle<int> SerumFinderAudioProcessorEditor::getDropZoneBounds() const
{
    const int height = kTitleHeight + kWaveHeight + kToolsHeight
                     + (shouldShowLongAudioHint() ? kHintHeight : 0)
                     + (audioProcessor.supportsReferenceCapture() ? kCaptureRowHeight : 0);
    return { 0, kHeaderHeight + kTabHeight, getWidth(), height };
}

juce::Rectangle<int> SerumFinderAudioProcessorEditor::getDropZoneTitleBounds() const
{
    return getDropZoneBounds().withHeight(kTitleHeight).reduced(kPanelInset, 0);
}

void SerumFinderAudioProcessorEditor::TabButton::paintButton(juce::Graphics& g, bool highlighted, bool down)
{
    auto r = getLocalBounds();
    const bool active = getToggleState();
    g.setColour(active || (isEnabled() && (highlighted || down)) ? kPanelBg : kRowBg);
    g.fillRect(r);
    g.setColour(gPal.border);
    g.fillRect(r.removeFromRight(1));
    g.setColour(active ? kAccent : gPal.border);
    g.fillRect(r.removeFromBottom(active ? 2 : 1));
    g.setColour(active || (isEnabled() && highlighted) ? kTextMain : kTextMuted);
    g.setFont(sf::font(13.0f, active));
    g.drawFittedText(getButtonText(), r.reduced(8, 0), juce::Justification::centred, 1);
    if (hasKeyboardFocus(false))
    {
        g.setColour(kSecondary);
        g.drawRect(r.reduced(1), 1);
    }
}

void SerumFinderAudioProcessorEditor::onSelectionChanged(bool isFinal)
{
    if (uiState == nullptr || captureInProgress())
        return;

    if (isFinal && uiState->loadedSampleDurationSec > 0.0 && !uiState->isSearching)
    {
        setQueryInfo("Selected "
                         + formatTimeRange(uiState->selectionStartSec, uiState->selectionEndSec, uiState->loadedSampleDurationSec)
                         + " - click Search to match this fragment",
                     SerumFinderAudioProcessor::UiState::InfoTone::Muted);
    }
    repaint(getDropZoneTitleBounds());
}

void SerumFinderAudioProcessorEditor::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark);

    // Header bar
    g.setColour(kPanelBg);
    g.fillRect(0, 0, getWidth(), kHeaderHeight);
    g.fillRect(0, getHeight() - kStatusHeight, getWidth(), kStatusHeight);
    g.setColour(gPal.border);
    g.fillRect(0, kHeaderHeight - 1, getWidth(), 1);
    g.fillRect(0, getHeight() - kStatusHeight, getWidth(), 1);

    const auto tabs = juce::Rectangle<int>(0, kHeaderHeight, getWidth(), kTabHeight);
    g.setColour(kRowBg);
    g.fillRect(tabs);
    g.setColour(gPal.border);
    g.fillRect(tabs.withTop(tabs.getBottom() - 1));

    if (uiState != nullptr && uiState->activeTab == 0)
    {
        const auto dropZone = getDropZoneBounds();
        auto query = dropZone.withY(dropZone.getBottom()).withHeight(kQueryHeight);
        auto filters = query.withY(query.getBottom()).withHeight(kFilterHeight);
        g.setColour(isDragOver ? kRowSelected : kPanelBg);
        g.fillRect(dropZone);
        g.fillRect(filters);
        g.setColour(kRowBg);
        g.fillRect(query);
        g.setColour(gPal.border);
        g.fillRect(query.removeFromBottom(1));
        g.fillRect(filters.removeFromBottom(1));
        g.fillRect(dropZone.withY(dropZone.getY() + kTitleHeight - 1).withHeight(1));
        g.fillRect(dropZone.withY(dropZone.getY() + kTitleHeight + kWaveHeight
                                   + (shouldShowLongAudioHint() ? kHintHeight : 0)).withHeight(1));

        const auto& sampleFile = uiState->loadedSampleFile;
        const bool sampleValid = uiState->loadedSampleValid;
        const double sampleDur = uiState->loadedSampleDurationSec;
        const auto& sampleErr = uiState->loadedSampleError;

        juce::Colour borderCol = gPal.border;
        if (isDragOver)
            borderCol = kAccent;
        else if (captureInProgress())
            borderCol = captureFinishing ? gPal.accent : gPal.danger;
        else if (sampleFile.existsAsFile() && !sampleValid)
            borderCol = gPal.warning;

        g.setColour(borderCol);
        if (borderCol != gPal.border)
            g.drawRect(dropZone, 1);
        else
            g.fillRect(dropZone.withY(dropZone.getBottom() - 1).withHeight(1));

        const auto topInfo = getDropZoneTitleBounds();
        if (captureInProgress())
        {
            g.setColour(captureFinishing ? gPal.accent : gPal.danger);
            g.setFont(sf::font(13.5f, true));
            juce::String title = captureFinishing ? "Finishing reference..." : "Recording reference";
            if (captureSource.isNotEmpty())
                title += "  |  " + captureSource;
            g.drawText(title, topInfo, juce::Justification::centredLeft, true);
        }
        else if (sampleFile.existsAsFile())
        {
            auto titleRect = topInfo;
            g.setColour(sampleValid ? kTextMain : gPal.warning);
            g.setFont(sf::font(13.5f, true));
            juce::String durText = sampleDur > 0.0
                                       ? (" (" + formatTimeSec(sampleDur, sampleDur >= 60.0) + ")")
                                       : "";
            double dStart = 0.0;
            double dEnd = 0.0;
            bool dHasSpan = false;
            bool dValid = false;
            juce::String selInfo;
            if (sampleDur > 0.0 && waveformSelector != nullptr
                && waveformSelector->isDrawingNewSelection(dStart, dEnd, dHasSpan, dValid))
            {
                if (dHasSpan)
                {
                    selInfo = "  |  New fragment: " + formatTimeRange(dStart, dEnd, sampleDur);
                    if (!dValid)
                        selInfo += " (min " + juce::String(juce::jmin(sampleDur, kMinSelectionSec), 1) + "s)";
                }
                else
                {
                    selInfo = "  |  Drag to select new fragment...";
                }
            }
            else
            {
                selInfo = (sampleDur > 0.0 && uiState->selectionEndSec > uiState->selectionStartSec)
                              ? ("  |  Fragment: " + formatTimeRange(uiState->selectionStartSec,
                                                                     uiState->selectionEndSec,
                                                                     sampleDur))
                              : "  |  Drop another file to replace";
            }
            juce::String headerLine = sampleValid
                                          ? ("Loaded: " + sampleFile.getFileName() + durText + selInfo)
                                          : (sampleErr.isNotEmpty()
                                                 ? sampleErr
                                                 : ("Unreadable audio: " + sampleFile.getFileName()));
            g.drawText(headerLine, titleRect, juce::Justification::centredLeft, true);
        }
        else
        {
            g.setColour(kTextMain);
            g.setFont(sf::font(14.5f, true));
            g.drawText("Record or drop reference audio to find similar sounds",
                       topInfo.translated(0, kTitleHeight).withHeight(kWaveHeight),
                       juce::Justification::centred);
        }

        if (!captureErrorLabel.isVisible())
        {
            auto meter = captureMeterBounds;
            g.setColour(kTextMuted);
            g.setFont(sf::font(12.0f));
            g.drawText("Input level", meter.removeFromLeft(66), juce::Justification::centredLeft);
            auto elapsed = meter.removeFromRight(66);
            g.drawText(formatTimeSec(captureSeconds, true), elapsed, juce::Justification::centredRight);
            meter.removeFromRight(kGap);
            auto track = meter.withSizeKeepingCentre(meter.getWidth(), 6).toFloat();
            g.setColour(gPal.border);
            g.fillRect(track);
            const float level = std::sqrt(juce::jlimit(0.0f, 1.0f, captureLevel));
            if (level > 0.0f)
            {
                g.setColour(captureLevel >= 0.98f ? gPal.danger : gPal.accent);
                g.fillRect(track.withWidth(track.getWidth() * level));
            }
        }
    }
}

void SerumFinderAudioProcessorEditor::resized()
{
    if (uiState != nullptr && getWidth() >= 680 && getHeight() >= 480)
    {
        uiState->editorWidth = getWidth();
        uiState->editorHeight = getHeight();
    }

    auto area = getLocalBounds();
    auto header = area.removeFromTop(kHeaderHeight).reduced(kPanelInset, 5);
    if (brandButton != nullptr)
        brandButton->setBounds(header.removeFromLeft(brandButton->preferredWidth()));
#if JUCE_WINDOWS
    if (standaloneCapture)
        pinButton.setBounds(header.removeFromLeft(54).reduced(2, 0));
#endif
    if (aboutOverlay != nullptr)
        aboutOverlay->setBounds(getLocalBounds());
    themeToggle.setBounds(header.removeFromRight(28).withSizeKeepingCentre(26, 26));
    auto tabs = area.removeFromTop(kTabHeight);
    searchTabBtn.setBounds(tabs.removeFromLeft(76));
    historyTabBtn.setBounds(tabs.removeFromLeft(84));
    settingsTabBtn.setBounds(tabs.removeFromLeft(152));
    auto footer = area.removeFromBottom(kStatusHeight).reduced(kPanelInset, 2);
    restartBackendBtn.setVisible(backendFailed);
    if (backendFailed)
        restartBackendBtn.setBounds(footer.removeFromLeft(70).reduced(0, 1));
    statusLabel.setBounds(footer.removeFromLeft(backendFailed ? 190 : 260));
    ongoingProgressBar.setBounds(footer.removeFromRight(86).withSizeKeepingCentre(86, 5));
    scanStatusLabel.setBounds(footer.withTrimmedRight(kGap));

    if (uiState == nullptr || uiState->activeTab == 0)
    {
        auto reference = area.removeFromTop(getDropZoneBounds().getHeight()).reduced(kPanelInset, 0);
        reference.removeFromTop(kTitleHeight);
        auto waveRow = reference.removeFromTop(kWaveHeight);
        if (waveformSelector != nullptr)
            waveformSelector->setBounds(waveRow.reduced(0, 2));
        if (shouldShowLongAudioHint())
            longAudioHintLabel.setBounds(reference.removeFromTop(kHintHeight));

        auto tools = reference.removeFromTop(kToolsHeight).reduced(0, 3);
        inputPlayPauseBtn.setBounds(tools.removeFromLeft(30));
        tools.removeFromLeft(4);
        if (audioProcessor.supportsReferenceCapture())
            recordButton.setBounds(tools.removeFromLeft(76).reduced(2, 0));
        browseAudioBtn.setBounds(tools.removeFromLeft(134).reduced(2, 0));
        clearInputBtn.setBounds(tools.removeFromLeft(60).reduced(2, 0));
        refBackBtn.setBounds(tools.removeFromLeft(30).reduced(2, 0));
        refForwardBtn.setBounds(tools.removeFromLeft(30).reduced(2, 0));
        volumeSlider.setBounds(tools.removeFromRight(135).reduced(2, 0));
        volumeLabel.setBounds(tools.removeFromRight(35));

        if (audioProcessor.supportsReferenceCapture())
        {
            auto captureRow = reference.removeFromTop(kCaptureRowHeight).reduced(0, 3);
#if JUCE_WINDOWS
            if (standaloneCapture)
                endpointButton.setBounds(captureRow.removeFromLeft(juce::jmin(254, captureRow.getWidth() / 2)).reduced(2, 0));
#endif
            captureMeterBounds = captureRow.withTrimmedLeft(kGap);
            captureErrorLabel.setBounds(captureMeterBounds);
        }

        queryInfoLabel.setBounds(area.removeFromTop(kQueryHeight).reduced(kPanelInset, 0));
        auto filterRow = area.removeFromTop(kFilterHeight).reduced(kPanelInset, 3);
        samplesToggle.setBounds(filterRow.removeFromLeft(92));
        presetsToggle.setBounds(filterRow.removeFromLeft(130));
        filterRow.removeFromLeft(kGap);
        excludeArpsToggle.setBounds(filterRow.removeFromLeft(90));
        deepToggle.setBounds(filterRow.removeFromLeft(60));
        favsToggle.setBounds(filterRow.removeFromLeft(58));
        filterRow.removeFromLeft(6);
        searchNowBtn.setBounds(filterRow.removeFromRight(92));
        filterRow.removeFromRight(kGap);
        rootCombo.setBounds(filterRow.removeFromRight(64));
        midiToggle.setBounds(filterRow.removeFromRight(58));
        topKLabel.setBounds(filterRow.removeFromLeft(44));
        topKSlider.setBounds(filterRow.removeFromLeft(juce::jmax(0, juce::jmin(112, filterRow.getWidth() - 8))));
        resultsListBox.setBounds(area);
    }
    else if (uiState->activeTab == static_cast<int>(ActiveTab::History))
    {
        resultsListBox.setBounds(area);
    }
    else
    {
        auto content = area.reduced(kPanelInset, kGap);
        auto placePathRow = [&](juce::Label& lbl, juce::TextEditor& ed, juce::TextButton& btn) {
            auto row = content.removeFromTop(28);
            lbl.setBounds(row.removeFromLeft(205));
            btn.setBounds(row.removeFromRight(36).reduced(2, 0));
            ed.setBounds(row.reduced(2, 1));
            content.removeFromTop(8);
        };

        placePathRow(s2PluginLbl, s2PluginEdit, s2PluginBrowse);

        auto libsBar = content.removeFromTop(28);
        libsHeaderLbl.setBounds(libsBar.removeFromLeft(102));
        addFolderBtn.setBounds(libsBar.removeFromLeft(112).reduced(2, 0));
        createLibBtn.setBounds(libsBar.removeFromLeft(146).reduced(2, 0));
        detectPathsBtn.setBounds(libsBar.removeFromLeft(100).reduced(2, 0));
        saveConfigBtn.setBounds(libsBar.removeFromRight(94).reduced(2, 0));

        content.removeFromTop(6);
        librariesListBox.setBounds(content.removeFromTop(120));
        content.removeFromTop(8);

        auto actionRow = content.removeFromTop(28);
        constexpr int startW = 185;
        constexpr int gap1 = 6;
        constexpr int stopW = 76;
        constexpr int gap2 = 10;
        constexpr int retryW = 108;
        constexpr int totalW = startW + gap1 + stopW + gap2 + retryW;
        auto centeredRow = actionRow.withSizeKeepingCentre(juce::jmin(actionRow.getWidth(), totalW), actionRow.getHeight());
        startIndexBtn.setBounds(centeredRow.removeFromLeft(startW).reduced(2, 0));
        centeredRow.removeFromLeft(gap1);
        stopIndexBtn.setBounds(centeredRow.removeFromLeft(stopW).reduced(2, 0));
        centeredRow.removeFromLeft(gap2);
        retryFailedToggle.setBounds(centeredRow.removeFromLeft(retryW));

        content.removeFromTop(8);
        indexProgressBar.setBounds(content.removeFromTop(20));
        content.removeFromTop(6);
        indexStatsLabel.setBounds(content.removeFromTop(20));
        content.removeFromTop(4);
        indexLogBox.setBounds(content);
    }
}

void SerumFinderAudioProcessorEditor::switchTab(ActiveTab tab)
{
    if (captureInProgress())
        tab = ActiveTab::Search;
    uiState->activeTab = static_cast<int>(tab);
    const bool isSearch = (tab == ActiveTab::Search);
    const bool isHistory = (tab == ActiveTab::History);
    if (isHistory && !uiState->historyView)
        enterHistoryView();
    else if (!isHistory && uiState->historyView)
        leaveHistoryView(true);

    juce::Component* searchComps[] = {
        &browseAudioBtn, &clearInputBtn, &refBackBtn, &refForwardBtn, &volumeLabel, &volumeSlider,
        &samplesToggle, &presetsToggle, &excludeArpsToggle, &deepToggle, &favsToggle, &topKLabel, &topKSlider, &searchNowBtn, &queryInfoLabel,
        &midiToggle, &rootCombo
    };
    for (auto* c : searchComps)
        c->setVisible(isSearch);
    resultsListBox.setVisible(isSearch || isHistory);
    syncSearchControlsFromState();

    juce::Component* settingsComps[] = {
        &s2PluginLbl, &s2PluginEdit, &s2PluginBrowse,
        &libsHeaderLbl, &addFolderBtn, &createLibBtn, &detectPathsBtn, &saveConfigBtn, &librariesListBox,
        &startIndexBtn, &stopIndexBtn, &retryFailedToggle,
        &indexProgressBar, &indexStatsLabel, &indexLogBox
    };
    const bool isSettings = (tab == ActiveTab::Settings);
    for (auto* c : settingsComps)
        c->setVisible(isSettings);

    if (isSettings)
        pollIndexStatusAsync();

    searchTabBtn.setToggleState(isSearch, juce::dontSendNotification);
    historyTabBtn.setToggleState(isHistory, juce::dontSendNotification);
    settingsTabBtn.setToggleState(isSettings, juce::dontSendNotification);
    refreshIndexStatusDisplay();
    resized();
    repaint();
}

bool SerumFinderAudioProcessorEditor::isInterestedInFileDrag(const juce::StringArray& files)
{
    if (captureInProgress())
        return false;
    for (const auto& path : files)
        if (isSupportedAudioFile(juce::File(path)) || isPresetFile(juce::File(path)))
            return true;
    return false;
}

void SerumFinderAudioProcessorEditor::fileDragEnter(const juce::StringArray&, int, int)
{
    if (captureInProgress())
        return;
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
    if (captureInProgress())
        return;
    for (const auto& path : files)
    {
        juce::File f(path);
        if (isSupportedAudioFile(f))
        {
            switchTab(ActiveTab::Search);
            loadSampleFile(f, true);
            break;
        }
        if (isPresetFile(f))
        {
            switchTab(ActiveTab::Search);
            loadPresetAsReference(f);
            break;
        }
    }
}

namespace
{
juce::File favoritesFile() { return sf::appDataDir().getChildFile("favorites.json"); }
}

void SerumFinderAudioProcessorEditor::loadFavorites()
{
    if (uiState->favoritesLoaded)
        return;
    uiState->favoritesLoaded = true;
    const auto parsed = juce::JSON::parse(favoritesFile());
    if (auto* arr = parsed.getArray())
        for (const auto& v : *arr)
        {
            SearchMatch m;
            m.presetName = v.getProperty("name", {}).toString();
            m.source = v.getProperty("source", "preset").toString();
            m.libraryName = v.getProperty("library", {}).toString();
            m.extension = v.getProperty("extension", {}).toString();
            m.path = v.getProperty("path", {}).toString();
            m.previewPath = v.getProperty("preview", {}).toString();
            m.previewRoot = static_cast<int>(v.getProperty("root", 60));
            m.scorePct = -1.0;  // no similarity outside a search
            if (m.path.isNotEmpty())
                uiState->favorites.add(m);
        }
}

void SerumFinderAudioProcessorEditor::saveFavorites() const
{
    juce::Array<juce::var> arr;
    for (const auto& m : uiState->favorites)
    {
        auto* o = new juce::DynamicObject();
        o->setProperty("name", m.presetName);
        o->setProperty("source", m.source);
        o->setProperty("library", m.libraryName);
        o->setProperty("extension", m.extension);
        o->setProperty("path", m.path);
        o->setProperty("preview", m.previewPath);
        o->setProperty("root", m.previewRoot);
        arr.add(juce::var(o));
    }
    const auto f = favoritesFile();
    f.getParentDirectory().createDirectory();
    f.replaceWithText(juce::JSON::toString(juce::var(arr), false));
}

bool SerumFinderAudioProcessorEditor::isFavorite(const SearchMatch& match) const
{
    return std::any_of(uiState->favorites.begin(), uiState->favorites.end(), [&match](const SearchMatch& m) {
        return m.path == match.path && m.source == match.source;
    });
}

void SerumFinderAudioProcessorEditor::toggleFavorite(const SearchMatch& match)
{
    loadFavorites();
    for (int i = 0; i < uiState->favorites.size(); ++i)
        if (uiState->favorites.getReference(i).path == match.path && uiState->favorites.getReference(i).source == match.source)
        {
            uiState->favorites.remove(i);
            if (uiState->favoritesView)
                setFavoritesView(true);  // refresh the shown list
            saveFavorites();
            return;
        }
    auto fav = match;
    fav.scorePct = -1.0;
    fav.rating = 0;
    fav.rank = 0;
    uiState->favorites.add(fav);
    saveFavorites();
}

void SerumFinderAudioProcessorEditor::setFavoritesView(bool on)
{
    if (captureInProgress())
        return;
    loadFavorites();
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    if (on && !uiState->favoritesView)
    {
        uiState->savedMatches = uiState->matches;
        uiState->savedRequest = uiState->resultsRequest;
    }
    else if (!on && uiState->favoritesView)
    {
        uiState->matches = uiState->savedMatches;
        uiState->resultsRequest = uiState->savedRequest;
        uiState->savedMatches.clear();
    }
    uiState->favoritesView = on;
    if (on)
    {
        uiState->matches = uiState->favorites;
        uiState->resultsRequest = {};
    }
    ++uiState->searchGeneration;
    resultsListBox.deselectAllRows();
    resultsListBox.updateContent();
    syncSearchControlsFromState();
    repaintAll(*this);
}

// A dropped Serum preset becomes a reference through its rendered preview, never as preset data.
void SerumFinderAudioProcessorEditor::loadPresetAsReference(const juce::File& preset)
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    setStatusInfo("Rendering " + preset.getFileName() + "...", Tone::Warning);
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, client = backend, preset] {
        juce::String wav, error;
        const bool ok = client->presetPreview(preset.getFullPathName(), wav, error);
        juce::MessageManager::callAsync([safeThis, ok, wav, error, preset] {
            if (safeThis == nullptr)
                return;
            if (ok)
            {
                safeThis->pendingRefName = preset.getFileName();
                safeThis->loadSampleFile(juce::File(wav), true);
            }
            else
                safeThis->setStatusInfo("Preset preview failed: " + error, Tone::Danger);
        });
    });
}

int SerumFinderAudioProcessorEditor::getNumRows()
{
    return uiState->matches.size();
}

void SerumFinderAudioProcessorEditor::paintListBoxItem(int, juce::Graphics&, int, int, bool)
{
}

juce::Component* SerumFinderAudioProcessorEditor::refreshComponentForRow(
    int rowNumber, bool isRowSelected, juce::Component* existingComponentToUpdate)
{
    if (rowNumber < 0 || rowNumber >= uiState->matches.size())
    {
        delete existingComponentToUpdate;  // ListBox contract: no component for rows past the end
        return nullptr;
    }
    auto* rowComp = dynamic_cast<ResultRowComponent*>(existingComponentToUpdate);
    if (rowComp == nullptr)
    {
        delete existingComponentToUpdate;
        rowComp = new ResultRowComponent(*this);
    }
    rowComp->update(rowNumber, uiState->matches.getReference(rowNumber), isRowSelected);
    return rowComp;
}

void SerumFinderAudioProcessorEditor::listBoxItemDoubleClicked(int row, const juce::MouseEvent& e)
{
    if (isPrimaryResultClick(e))
        playMatchAtRow(row);
}

void SerumFinderAudioProcessorEditor::selectedRowsChanged(int)
{
    syncSamplerToSelection();
}

void SerumFinderAudioProcessorEditor::syncSamplerToSelection()
{
    const int row = resultsListBox.getSelectedRow();
    if (!audioProcessor.isMidiMode() || !juce::isPositiveAndBelow(row, uiState->matches.size()))
        return;
    const auto& m = uiState->matches.getReference(row);
    const auto path = m.auditionPath();
    if (path.isNotEmpty())
        audioProcessor.loadSamplerSound(juce::File(path), m.isSample() ? -1 : m.previewRoot);
}

void SerumFinderAudioProcessorEditor::returnKeyPressed(int row)
{
    playMatchAtRow(row);
}

bool SerumFinderAudioProcessorEditor::keyPressed(const juce::KeyPress& key)
{
    if (!captureInProgress() && key == juce::KeyPress(juce::KeyPress::F10Key, juce::ModifierKeys::shiftModifier, 0)
        && resultsListBox.hasKeyboardFocus(false) && resultsListBox.getSelectedRow() >= 0)
    {
        const int row = resultsListBox.getSelectedRow();
        if (juce::isPositiveAndBelow(row, uiState->matches.size()))
        {
            showResultMenu(uiState->matches[row], uiState->searchGeneration,
                           juce::PopupMenu::Options().withTargetComponent(&resultsListBox).withTargetScreenArea(
                               resultsListBox.localAreaToGlobal(resultsListBox.getRowPosition(row, true))));
            return true;
        }
    }
    if (!(standaloneCapture && captureInProgress())
        && key == juce::KeyPress::spaceKey && resultsListBox.hasKeyboardFocus(false)
        && resultsListBox.getSelectedRow() >= 0)
    {
        playMatchAtRow(resultsListBox.getSelectedRow());
        return true;
    }
    return false;
}

bool SerumFinderAudioProcessorEditor::isPathCurrentlyPlaying(const juce::String& path) const
{
    return path.isNotEmpty() && audioProcessor.isPreviewPlaying() && uiState->currentlyPlayingPath == path;
}

void SerumFinderAudioProcessorEditor::updatePlaybackIcons()
{
    inputPlayPauseBtn.setPlaying(isPathCurrentlyPlaying(uiState->loadedSampleFile.getFullPathName()));
    resultsListBox.updateContent();
    resultsListBox.repaint();
}

void SerumFinderAudioProcessorEditor::togglePlayFile(
    const juce::File& file, const juce::String& displayLabel, double startSec, double endSec)
{
    if (standaloneCapture && captureInProgress())
        return;

    auto full = file.getFullPathName();
    if (isPathCurrentlyPlaying(full))
    {
        audioProcessor.stopPreview();
        uiState->currentlyPlayingPath.clear();
        setQueryInfo("Paused: " + displayLabel, SerumFinderAudioProcessor::UiState::InfoTone::Muted);
        updatePlaybackIcons();
        return;
    }

    if (!audioProcessor.playPreviewFile(file, startSec, endSec))
    {
        uiState->currentlyPlayingPath.clear();
        setQueryInfo("Audio file missing or unreadable: " + full, SerumFinderAudioProcessor::UiState::InfoTone::Warning);
        updatePlaybackIcons();
        return;
    }

    uiState->currentlyPlayingPath = full;
    setQueryInfo("Playing " + displayLabel, SerumFinderAudioProcessor::UiState::InfoTone::Muted);
    updatePlaybackIcons();
}

void SerumFinderAudioProcessorEditor::seekAndPlayLoadedSample(double seekSec)
{
    if (captureInProgress() || uiState == nullptr || !uiState->loadedSampleFile.existsAsFile()
        || !uiState->loadedSamplePlayable || uiState->loadedSampleDurationSec <= 0.0)
        return;

    const double dur = uiState->loadedSampleDurationSec;
    const double selStart = (uiState->selectionEndSec > uiState->selectionStartSec)
                                ? juce::jlimit(0.0, dur, uiState->selectionStartSec)
                                : 0.0;
    const double selEnd = (uiState->selectionEndSec > uiState->selectionStartSec)
                              ? juce::jlimit(selStart, dur, uiState->selectionEndSec)
                              : dur;
    const double clampedSeek = juce::jlimit(selStart, selEnd, seekSec);
    const juce::String full = uiState->loadedSampleFile.getFullPathName();
    const bool wasPlayingLoaded = isPathCurrentlyPlaying(full);

    if (!audioProcessor.playPreviewFile(uiState->loadedSampleFile, selStart, selEnd, clampedSeek))
    {
        uiState->currentlyPlayingPath.clear();
        setQueryInfo("Audio file missing or unreadable: " + full, SerumFinderAudioProcessor::UiState::InfoTone::Warning);
        updatePlaybackIcons();
        return;
    }

    uiState->currentlyPlayingPath = full;
    if (!wasPlayingLoaded)
    {
        juce::String label = uiState->loadedSampleFile.getFileName();
        if (selEnd > selStart)
            label += " [" + formatTimeRange(selStart, selEnd, dur) + "]";
        setQueryInfo("Playing " + label, SerumFinderAudioProcessor::UiState::InfoTone::Muted);
        updatePlaybackIcons();
    }
}

void SerumFinderAudioProcessorEditor::playMatchAtRow(int row)
{
    if ((standaloneCapture && captureInProgress()) || row < 0 || row >= uiState->matches.size())
        return;
    const auto& m = uiState->matches.getReference(row);
    if (uiState->pendingTrashFile != juce::File() && juce::File(m.path) == uiState->pendingTrashFile)
        return;
    if (m.auditionPath().isEmpty())
    {
        setQueryInfo("No preview available for " + m.presetName, SerumFinderAudioProcessor::UiState::InfoTone::Warning);
        return;
    }
    togglePlayFile(juce::File(m.auditionPath()), m.presetName + " (" + juce::String(m.scorePct, 1) + "%)");
}

void SerumFinderAudioProcessorEditor::revealMatchAtRow(int row)
{
    if (captureInProgress() || row < 0 || row >= uiState->matches.size())
        return;
    auto path = uiState->matches.getReference(row).path;
    juce::Thread::launch([aliveFlag = alive, client = backend, path] {
        if (path.isNotEmpty() && aliveFlag->load(std::memory_order_acquire))
            client->revealFile(path);
    });
}

void SerumFinderAudioProcessorEditor::dragMatchAtRow(int row)
{
    if (captureInProgress() || isDraggingOut || row < 0 || row >= uiState->matches.size())
        return;
    const auto& match = uiState->matches.getReference(row);
    const auto path = match.path;
    if (uiState->pendingTrashFile != juce::File() && juce::File(path) == uiState->pendingTrashFile)
        return;
    const auto name = match.presetName;
    const bool isSample = match.isSample();
    if (path.isEmpty() || !juce::File(path).existsAsFile())
    {
        setQueryInfo(juce::String(isSample ? "Sample file missing: " : "Preset file missing: ") + path, SerumFinderAudioProcessor::UiState::InfoTone::Warning);
        return;
    }

    isDraggingOut = true;
    setQueryInfo(juce::String(isSample ? "Dragging original sample: " : "Dragging preset into Serum 2: ") + name, SerumFinderAudioProcessor::UiState::InfoTone::Muted);
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    if (!performExternalDragDropOfFiles({ path }, false, this, [safeThis] {
        if (safeThis != nullptr)
            safeThis->isDraggingOut = false;
    }))
        isDraggingOut = false;
}

SerumFinderAudioProcessorEditor* SerumFinderAudioProcessorEditor::editorForState(const std::shared_ptr<UiState>& state)
{
    for (auto* editor : liveEditors())
        if (editor->uiState == state)
            return editor;
    return nullptr;
}

bool SerumFinderAudioProcessorEditor::canActOnResult(juce::uint64 generation, const SearchMatch& match) const
{
    return !captureInProgress() && generation == uiState->searchGeneration && !uiState->isSearching && !uiState->resultActionPending
        && match.path.isNotEmpty()
        && std::any_of(uiState->matches.begin(), uiState->matches.end(), [&match](const SearchMatch& current) {
            return current.path == match.path && current.source == match.source;
        });
}

bool SerumFinderAudioProcessorEditor::canTrashOriginal(const SearchMatch& match) const
{
    if (!sf::supportsResultTrash || isDraggingOut || !juce::File::isAbsolutePath(match.path))
        return false;

    const juce::File original(match.path);
    return original != uiState->loadedSampleFile
        && (match.isSample() || !juce::File::isAbsolutePath(match.previewPath)
                             || original != juce::File(match.previewPath));
}

void SerumFinderAudioProcessorEditor::showResultMenu(const SearchMatch& match, juce::uint64 generation,
                                                     juce::PopupMenu::Options options)
{
    if (captureInProgress())
        return;

    const bool ready = canActOnResult(generation, match);
    const bool canRate = ready && uiState->resultsRequest.file != juce::File();
    const auto kind = match.isSample() ? "sample" : "preset";
    const bool absolutePath = juce::File::isAbsolutePath(match.path);
    const bool isReference = absolutePath && juce::File(match.path) == uiState->loadedSampleFile;

    enum { badMatch = 1, goodMatch, clearRating, moveToTrash, toggleFav };
    juce::PopupMenu menu;
    menu.setLookAndFeel(&lookAndFeel);
    if (uiState->resultActionPending)
        menu.addSectionHeader("Result action in progress");
    else if (uiState->isSearching)
        menu.addSectionHeader("Search in progress");
    else if (!canRate)
        menu.addSectionHeader("Run Search to rate these matches");
    menu.addItem(badMatch, "Bad match", canRate && match.rating != -1, match.rating == -1);
    menu.addItem(goodMatch, "Good match", canRate && match.rating != 1, match.rating == 1);
    menu.addItem(clearRating, "Clear rating", canRate && match.rating != 0);
    menu.addSeparator();
    menu.addItem(toggleFav, "Favorite", match.path.isNotEmpty(), isFavorite(match));
    menu.addSeparator();
    menu.addItem(moveToTrash, isReference ? juce::String("Cannot move the current reference")
                                         : juce::String("Move ") + kind + " to " + kTrashName + "…",
                 ready && canTrashOriginal(match));

    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    menu.showMenuAsync(options.withDeletionCheck(*this), [safeThis, match, generation](int choice) {
        if (safeThis == nullptr)
            return;
        switch (choice)
        {
            case badMatch:    safeThis->saveResultRating(generation, match, -1); break;
            case goodMatch:   safeThis->saveResultRating(generation, match, 1); break;
            case clearRating: safeThis->saveResultRating(generation, match, 0); break;
            case moveToTrash: safeThis->confirmTrashResult(generation, match); break;
            case toggleFav:   safeThis->toggleFavorite(match); break;
            default: break;
        }
    });
}

void SerumFinderAudioProcessorEditor::saveResultRating(juce::uint64 generation, const SearchMatch& match, int rating)
{
    const auto request = uiState->resultsRequest;
    if (!canActOnResult(generation, match) || request.file == juce::File())
        return;

    uiState->resultActionPending = true;
    setQueryInfo("Saving match feedback…", UiState::InfoTone::Muted);
    if (!juce::Thread::launch([state = uiState, client = backend, generation, request, match, rating] {
        juce::String error;
        const bool ok = client->saveSearchFeedback(request, match, rating, error);
        juce::MessageManager::callAsync([state, client, generation, request, match, rating, ok, error] {
            state->resultActionPending = false;
            if (generation != state->searchGeneration)
            {
                startDeferredSearch(state, client);
                if (!ok)
                    if (auto* editor = editorForState(state))
                        editor->resultDialog = juce::AlertWindow::showScopedAsync(
                            juce::MessageBoxOptions().withIconType(juce::MessageBoxIconType::WarningIcon)
                                .withTitle("Feedback not saved").withMessage(error)
                                .withButton("OK").withAssociatedComponent(editor), nullptr);
                return;
            }
            if (!ok)
            {
                state->queryInfoText = "Feedback not saved: " + error;
                state->queryInfoTone = UiState::InfoTone::Warning;
                if (auto* editor = editorForState(state))
                    editor->syncSearchControlsFromState();
                return;
            }

            for (auto& result : state->matches)
                if (result.path == match.path && result.source == match.source)
                    result.rating = rating;
            startSearch(state, client, request, "Feedback saved");
        });
    }))
    {
        uiState->resultActionPending = false;
        setQueryInfo("Could not start saving feedback.", UiState::InfoTone::Warning);
    }
}

void SerumFinderAudioProcessorEditor::confirmTrashResult(juce::uint64 generation, const SearchMatch& match)
{
    if (trashConfirmation != nullptr || !canActOnResult(generation, match) || !canTrashOriginal(match))
        return;

    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    const auto kind = match.isSample() ? "sample" : "preset";
    trashConfirmation = std::make_unique<juce::AlertWindow>(
        juce::String("Move original ") + kind + " to " + kTrashName + "?",
        "Move only this file? It may be used by other projects.", juce::MessageBoxIconType::WarningIcon, this);
    trashConfirmation->setLookAndFeel(&lookAndFeel);
    trashConfirmation->addTextEditor("original", juce::File(match.path).getFullPathName(), "Original file");
    trashConfirmation->getTextEditor("original")->setReadOnly(true);
    // Only activating Move returns 1; closing or pressing Escape is not consent.
    trashConfirmation->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey),
                                 juce::KeyPress(juce::KeyPress::returnKey));
    trashConfirmation->addButton(juce::String("Move to ") + kTrashName, 1);
    trashConfirmation->enterModalState(true, juce::ModalCallbackFunction::create([safeThis, generation, match](int choice) {
        if (safeThis == nullptr)
            return;
        safeThis->trashConfirmation.reset();
        if (choice == 1)
            safeThis->trashResult(generation, match);
    }), false);
}

void SerumFinderAudioProcessorEditor::trashResult(juce::uint64 generation, const SearchMatch& match)
{
    if (!canActOnResult(generation, match) || !canTrashOriginal(match))
        return;
    const juce::File original(match.path);

    uiState->resultActionPending = true;
    uiState->pendingTrashFile = original;
    setQueryInfo(juce::String("Moving original to ") + kTrashName + "…", UiState::InfoTone::Muted);
    if (!juce::Thread::launch([state = uiState, client = backend, generation, original] {
        const auto error = sf::moveOriginalToTrash(original);
        juce::MessageManager::callAsync([state, client, generation, original, error] {
            state->resultActionPending = false;
            state->pendingTrashFile = juce::File();
            auto* editor = editorForState(state);
            const bool sameResults = state->searchGeneration == generation;
            if (error.isNotEmpty())
            {
                startDeferredSearch(state, client);
                const auto title = juce::String("Could not move original to ") + kTrashName;
                if (sameResults)
                {
                    state->queryInfoText = title + ": " + error;
                    state->queryInfoTone = UiState::InfoTone::Warning;
                    if (editor != nullptr)
                        editor->syncSearchControlsFromState();
                }
                if (editor != nullptr)
                    editor->resultDialog = juce::AlertWindow::showScopedAsync(
                        juce::MessageBoxOptions().withIconType(juce::MessageBoxIconType::WarningIcon)
                            .withTitle(title).withMessage(error + "\n\n" + original.getFullPathName())
                            .withButton("OK").withAssociatedComponent(editor), nullptr);
                return;
            }

            const int removed = state->matches.removeIf([&original](const SearchMatch& result) {
                return result.path.isNotEmpty() && juce::File(result.path) == original;
            });
            if (editor != nullptr && state->currentlyPlayingPath.isNotEmpty()
                && juce::File(state->currentlyPlayingPath) == original)
            {
                editor->audioProcessor.stopPreview(true);
                state->currentlyPlayingPath.clear();
            }
            if (editor != nullptr && removed > 0)
                editor->resultsListBox.deselectAllRows();

            if (startDeferredSearch(state, client))
                return;
            if (sameResults)
            {
                const auto moved = juce::String("Moved to ") + kTrashName;
                const auto request = state->resultsRequest;
                if (request.file != juce::File() && request.file != original)
                {
                    startSearch(state, client, request, moved);
                    return;
                }
                state->queryInfoText = moved + ": " + original.getFileName();
                state->queryInfoTone = UiState::InfoTone::Success;
            }
            if (editor != nullptr)
                editor->syncSearchControlsFromState();
        });
    }))
    {
        uiState->resultActionPending = false;
        uiState->pendingTrashFile = juce::File();
        setQueryInfo("Could not start moving the original.", UiState::InfoTone::Warning);
    }
}

SerumFinderAudioProcessorEditor::CaptureUiState& SerumFinderAudioProcessorEditor::captureUiFor(
    const std::shared_ptr<UiState>& state)
{
    // The processor retains its UiState across editor closes; weak keys do not retain dead instances.
    using Key = std::weak_ptr<UiState>;
    static std::map<Key, CaptureUiState, std::owner_less<Key>> states;
    for (auto it = states.begin(); it != states.end();)
        if (it->first.expired())
            it = states.erase(it);
        else
            ++it;
    return states[Key(state)];
}

#if JUCE_WINDOWS
void SerumFinderAudioProcessorEditor::chooseCaptureEndpoint()
{
    if (!standaloneCapture || captureInProgress())
        return;

    auto endpoints = audioProcessor.captureEndpoints();
    juce::PopupMenu menu;
    menu.setLookAndFeel(&lookAndFeel);
    const auto systemDefault = std::find_if(endpoints.begin(), endpoints.end(), [](const auto& endpoint) {
        return endpoint.id.isEmpty();
    });
    juce::String defaultLabel = "Windows default";
    if (systemDefault != endpoints.end() && systemDefault->name.isNotEmpty())
        defaultLabel += " - " + systemDefault->name;
    menu.addItem(1, defaultLabel, true, captureUi.endpointId.isEmpty());
    menu.addSeparator();
    for (size_t i = 0; i < endpoints.size(); ++i)
        if (endpoints[i].id.isNotEmpty())
            menu.addItem(static_cast<int>(i) + 2, endpoints[i].name, true, endpoints[i].id == captureUi.endpointId);

    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&endpointButton).withDeletionCheck(*this),
                       [safeThis, endpoints = std::move(endpoints), defaultLabel](int choice) {
        if (safeThis == nullptr || safeThis->captureInProgress() || choice <= 0)
            return;
        if (choice == 1)
        {
            safeThis->captureUi.endpointId.clear();
            safeThis->captureUi.endpointLabel = defaultLabel;
        }
        else if (const auto i = static_cast<size_t>(choice - 2); i < endpoints.size())
        {
            safeThis->captureUi.endpointId = endpoints[i].id;
            safeThis->captureUi.endpointLabel = endpoints[i].name;
        }
        safeThis->captureUi.error.clear();
        safeThis->syncCaptureControls();
    });
}
#endif

void SerumFinderAudioProcessorEditor::toggleCapture()
{
    if (captureFinishing)
        return;
    if (captureActive)
    {
        audioProcessor.stopReferenceCapture();
        refreshCapture();
        return;
    }

    captureUi.error.clear();
    if (standaloneCapture)
    {
        audioProcessor.stopPreview(true);
        uiState->currentlyPlayingPath.clear();
    }
    const bool started = audioProcessor.startReferenceCapture(captureUi.endpointId);
    refreshCapture();
    if (!started && !captureInProgress() && captureUi.error.isEmpty())
        captureUi.error = "Could not start recording.";
    syncCaptureControls();
}

void SerumFinderAudioProcessorEditor::refreshCapture()
{
    auto snapshot = audioProcessor.referenceCaptureSnapshot();
    const bool wasBusy = captureInProgress();
    const bool phaseChanged = captureActive != snapshot.active || captureFinishing != snapshot.finishing;
    captureActive = snapshot.active;
    captureFinishing = snapshot.finishing;
    const bool busy = captureInProgress();

    const bool completed = !busy && captureUi.handledGeneration != snapshot.generation;
    if (!busy && !completed && !phaseChanged)
        return;

    if (capturePeakGeneration != snapshot.generation)
    {
        capturePeaks.clear();
        capturePeakGeneration = snapshot.generation;
    }
    if (!snapshot.waveform.empty())
    {
        capturePeaks.resize(snapshot.waveform.size());
        std::transform(snapshot.waveform.begin(), snapshot.waveform.end(), capturePeaks.begin(), [](const auto& range) {
            return juce::jlimit(0.0f, 1.0f, juce::jmax(std::abs(range.first), std::abs(range.second)));
        });
    }

    if (busy)
    {
        if (!wasBusy)
        {
            captureUi.error.clear();
            isDragOver = false;
        }
        if (captureSource != snapshot.source)
        {
            captureSource = snapshot.source;
            repaint(getDropZoneTitleBounds());
        }
        captureSeconds = snapshot.seconds;
        captureLevel = snapshot.active ? snapshot.level : 0.0f;
        waveformSelector->repaint();
        repaint(captureMeterBounds);
    }
    else if (completed)
    {
        captureUi.handledGeneration = snapshot.generation;
        if (snapshot.error.isNotEmpty())
            captureUi.error = snapshot.error;
        else if (snapshot.completedFile == juce::File())
            captureUi.error = "No usable audio was recorded.";
        else if (loadSampleFile(snapshot.completedFile, false, &capturePeaks))
            setQueryInfo("Recorded reference: select a fragment, audition, or click Search.", UiState::InfoTone::Muted);
        else
            captureUi.error = "The recorded audio could not be opened.";
    }

    if (!busy)
    {
        captureLevel = 0.0f;
        captureSeconds = 0.0;
        captureSource.clear();
        capturePeaks.clear();
    }

    if (phaseChanged || completed)
    {
        if (busy && uiState->activeTab != 0)
            switchTab(ActiveTab::Search);
        else
            syncSearchControlsFromState();
    }
}

void SerumFinderAudioProcessorEditor::syncCaptureControls()
{
    const bool busy = captureInProgress();
    const bool search = uiState->activeTab == 0;
    recordButton.setVisible(search && audioProcessor.supportsReferenceCapture());
    recordButton.setEnabled(!captureFinishing);
    recordButton.setButtonText(captureFinishing ? "Saving..." : captureActive ? "Stop" : "Record");
    recordButton.getProperties().set(sf::kRole, busy ? sf::kDanger : sf::kPrimary);
    recordButton.repaint();
    settingsTabBtn.setEnabled(!busy);
    browseAudioBtn.setEnabled(!busy);
    volumeSlider.setEnabled(!busy || !standaloneCapture);
    captureErrorLabel.setText(captureUi.error, juce::dontSendNotification);
    captureErrorLabel.setTooltip(captureUi.error);
    captureErrorLabel.setVisible(search && !busy && captureUi.error.isNotEmpty());
#if JUCE_WINDOWS
    if (standaloneCapture)
    {
        const auto label = captureUi.endpointLabel.isEmpty() ? juce::String("Windows default") : captureUi.endpointLabel;
        endpointButton.setButtonText(label);
        endpointButton.setTooltip("Capture playback output: " + label);
        endpointButton.setVisible(search);
        endpointButton.setEnabled(!busy);
    }
#endif
    repaint(captureMeterBounds);
}

void SerumFinderAudioProcessorEditor::timerCallback()
{
    tickCounter++;
    if (captureInProgress() || tickCounter % 6 == 0)
        refreshCapture();

    if (uiState->currentlyPlayingPath.isNotEmpty())
    {
        const bool wasPlayingLoaded = (uiState->currentlyPlayingPath == uiState->loadedSampleFile.getFullPathName());
        bool stoppedNow = false;
        if (!audioProcessor.isPreviewPlaying())
        {
            uiState->currentlyPlayingPath.clear();
            updatePlaybackIcons();
            stoppedNow = true;
        }
        if ((wasPlayingLoaded || stoppedNow) && waveformSelector != nullptr && waveformSelector->isVisible())
            waveformSelector->repaint();
    }

    if (isIndexing && tickCounter % 18 == 0)
        pollIndexStatusAsync();
    // Every 5 s while online; every second otherwise, so a crash is noticed (and auto-restarted) quickly.
    if (tickCounter % (backendOnline ? 150 : 30) == 0)
        updateBackendHealthAsync();
}

void SerumFinderAudioProcessorEditor::updateBackendHealthAsync()
{
    if (healthBusy->exchange(true))
        return;
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, client = backend, busy = healthBusy, restarting = restartBusy] {
        const auto st = client->pollStatus();
        busy->store(false);
        juce::MessageManager::callAsync([safeThis, st, restarting] {
            // A poll that raced with a manual restart must not flash the old error back up.
            if (safeThis != nullptr && !restarting->load())
                safeThis->applyBackendStatus(st);
        });
    });
}

void SerumFinderAudioProcessorEditor::applyBackendStatus(const BackendStatus& st)
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    using State = BackendStatus::State;

    const bool wasFailed = backendFailed;
    backendOnline = st.state == State::Online;
    backendFailed = st.state == State::Error;

    if (st.state == State::Online)
    {
        statusLabel.setTooltip({});
        statusLabel.setMouseCursor(juce::MouseCursor::NormalCursor);
        if (auto* obj = st.health.getDynamicObject())
        {
            const int samples = static_cast<int>(obj->getProperty("sample_count"));
            const int presets = static_cast<int>(obj->getProperty("preset_count"));
            const bool indexing = static_cast<bool>(obj->getProperty("indexing"));
            setStatusInfo("Online  |  " + juce::String(samples) + " samples  /  " + juce::String(presets) + " presets", Tone::Success);
            if (indexing || !indexStatusLoaded || isIndexing)
                pollIndexStatusAsync();
            if (!configLoaded)
                loadConfigAsync();
        }
    }
    else if (st.state == State::Starting)
    {
        const int m = st.elapsedSec / 60;
        const int s = st.elapsedSec % 60;
        setStatusInfo(st.retrying ? "Retrying... (" + st.reason + ")"
                                  : "Starting... " + juce::String(m) + ":" + juce::String(s).paddedLeft('0', 2)
                                        + " (" + st.reason + ")",
                      Tone::Warning);
        statusLabel.setTooltip(st.detail);
        statusLabel.setMouseCursor(juce::MouseCursor::NormalCursor);
    }
    else
    {
        setStatusInfo("Error (" + st.reason + ")", Tone::Danger);
        statusLabel.setTooltip(st.detail);
        statusLabel.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    }

    restartBackendBtn.setEnabled(true);
    if (wasFailed != backendFailed)
        resized();  // the Restart button sits in the footer next to the status
}

void SerumFinderAudioProcessorEditor::restartBackendAsync()
{
    if (restartBusy->exchange(true))
        return;
    // Hide the button straight away so it cannot be hammered; it only comes back if the
    // fresh backend fails too (after the automatic retries).
    backendFailed = false;
    backendOnline = false;
    restartBackendBtn.setEnabled(false);
    statusLabel.setTooltip({});
    statusLabel.setMouseCursor(juce::MouseCursor::NormalCursor);
    setStatusInfo("Restarting backend...", SerumFinderAudioProcessor::UiState::InfoTone::Warning);
    resized();

    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, client = backend, restarting = restartBusy] {
        client->forceRestart();
        restarting->store(false);
        juce::MessageManager::callAsync([safeThis] {
            if (safeThis != nullptr)
                safeThis->updateBackendHealthAsync();
        });
    });
}

juce::Colour SerumFinderAudioProcessorEditor::colourForTone(SerumFinderAudioProcessor::UiState::InfoTone tone)
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    switch (tone)
    {
        case Tone::Success: return gPal.success;
        case Tone::Warning: return gPal.warning;
        case Tone::Danger:  return gPal.danger;
        case Tone::Muted:
        default:            return kTextMuted;
    }
}

void SerumFinderAudioProcessorEditor::setQueryInfo(const juce::String& text, SerumFinderAudioProcessor::UiState::InfoTone tone)
{
    uiState->queryInfoText = text;
    uiState->queryInfoTone = tone;
    queryInfoLabel.setColour(juce::Label::textColourId, colourForTone(tone));
    if (hasEnabledSource())
        queryInfoLabel.setText(text, juce::dontSendNotification);
}

void SerumFinderAudioProcessorEditor::setStatusInfo(const juce::String& text, SerumFinderAudioProcessor::UiState::InfoTone tone)
{
    uiState->statusText = text;
    uiState->statusTone = tone;
    statusLabel.setColour(juce::Label::textColourId, colourForTone(tone));
    statusLabel.setText(text, juce::dontSendNotification);
}

void SerumFinderAudioProcessorEditor::syncSearchControlsFromState()
{
    const bool hasFile = uiState->loadedSampleFile.existsAsFile();
    const bool hasDuration = hasFile && uiState->loadedSampleDurationSec > 0.0;
    const bool showHint = shouldShowLongAudioHint();
    const bool hintVisibilityChanged = (longAudioHintLabel.isVisible() != showHint);

    const bool busy = captureInProgress();
    syncCaptureControls();
    clearInputBtn.setEnabled(!busy && hasFile);
    refBackBtn.setEnabled(!busy && uiState->refHistoryPos > 0);
    refForwardBtn.setEnabled(!busy && uiState->refHistoryPos + 1 < static_cast<int>(uiState->refHistory.size()));
    inputPlayPauseBtn.setEnabled(!busy && hasFile && uiState->loadedSamplePlayable);
    inputPlayPauseBtn.setVisible(uiState->activeTab == 0 && hasFile);
    inputPlayPauseBtn.setPlaying(hasFile && isPathCurrentlyPlaying(uiState->loadedSampleFile.getFullPathName()));
    if (waveformSelector != nullptr)
    {
        waveformSelector->setCaptureMode(busy);
        waveformSelector->setVisible(uiState->activeTab == 0 && (busy || hasDuration));
        waveformSelector->repaint();
    }
    longAudioHintLabel.setVisible(showHint);

    samplesToggle.setToggleState(uiState->includeSamples, juce::dontSendNotification);
    presetsToggle.setToggleState(uiState->includePresets, juce::dontSendNotification);
    favsToggle.setToggleState(uiState->favoritesView, juce::dontSendNotification);
    excludeArpsToggle.setToggleState(uiState->excludeArps, juce::dontSendNotification);
    deepToggle.setToggleState(uiState->deepMatch, juce::dontSendNotification);
    samplesToggle.setEnabled(!busy);
    presetsToggle.setEnabled(!busy);
    topKSlider.setEnabled(!busy);
    excludeArpsToggle.setEnabled(!busy && uiState->includePresets);
    deepToggle.setEnabled(!busy && uiState->includePresets);
    searchNowBtn.setButtonText(uiState->isSearching ? "Searching..." : "Search");
    searchNowBtn.setEnabled(!busy && hasFile && uiState->loadedSampleValid && !uiState->isSearching && hasEnabledSource());
    queryInfoLabel.setColour(juce::Label::textColourId, colourForTone(uiState->queryInfoTone));
    queryInfoLabel.setText(hasEnabledSource() ? uiState->queryInfoText
                                               : juce::String("No sources selected. Turn on Samples or Serum Presets."),
                           juce::dontSendNotification);
    resultsListBox.updateContent();
    resultsListBox.repaint();
    if (hintVisibilityChanged)
        resized();
    repaint();
}

void SerumFinderAudioProcessorEditor::clearLoadedSample()
{
    if (captureInProgress())
        return;

    captureUi.error.clear();
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    uiState->searchGeneration++;
    uiState->isSearching = false;
    uiState->loadedSampleFile = juce::File();
    uiState->loadedSampleDurationSec = 0.0;
    uiState->selectionStartSec = 0.0;
    uiState->selectionEndSec = 0.0;
    uiState->loadedSampleValid = false;
    uiState->loadedSamplePlayable = false;
    uiState->loadedSampleError.clear();
    uiState->loadedWaveformPeaks.clear();
    uiState->favoritesView = false;
    uiState->matches.clear();
    uiState->resultsRequest = {};
    uiState->deferredSearch.reset();
#if JUCE_MAC
    uiState->queryInfoText = "Drop any sample from Finder or your DAW browser.";
#else
    uiState->queryInfoText = "Drop any sample from Explorer or your DAW browser.";
#endif
    uiState->queryInfoTone = SerumFinderAudioProcessor::UiState::InfoTone::Muted;
    syncSearchControlsFromState();
}

void SerumFinderAudioProcessorEditor::analyzeLoadedSampleFile(const juce::File& file, bool resetSelection)
{
    uiState->loadedSampleFile = file;
    uiState->loadedSampleDurationSec = 0.0;
    uiState->loadedSampleValid = true;
    uiState->loadedSamplePlayable = false;
    uiState->loadedSampleError.clear();
    uiState->loadedWaveformPeaks.clear();

    if (file.getSize() == 0)
    {
        uiState->loadedSampleValid = false;
        uiState->loadedSampleError = "Empty file: " + file.getFileName() + " (0 bytes)";
        uiState->selectionStartSec = 0.0;
        uiState->selectionEndSec = 0.0;
        return;
    }

    if (auto reader = std::unique_ptr<juce::AudioFormatReader>(queryFormatManager.createReaderFor(file)))
    {
        if (reader->sampleRate > 0.0 && reader->lengthInSamples > 0)
        {
            const double dur = static_cast<double>(reader->lengthInSamples) / reader->sampleRate;
            uiState->loadedSamplePlayable = true;
            uiState->loadedSampleDurationSec = dur;

            const double minLen = juce::jmin(dur, kMinSelectionSec);
            const double maxLen = juce::jmin(dur, kMaxSelectionSec);
            if (resetSelection || uiState->selectionEndSec <= uiState->selectionStartSec)
            {
                uiState->selectionStartSec = 0.0;
                uiState->selectionEndSec = juce::jmin(dur, kDefaultSelectionSec);
            }
            else
            {
                double s = juce::jlimit(0.0, juce::jmax(0.0, dur - minLen), uiState->selectionStartSec);
                double e = juce::jlimit(juce::jmin(dur, s + minLen), juce::jmin(dur, s + maxLen), uiState->selectionEndSec);
                if (e - s < minLen)
                    s = juce::jmax(0.0, e - minLen);
                uiState->selectionStartSec = s;
                uiState->selectionEndSec = e;
            }

            uiState->loadedWaveformPeaks = readWaveformPeaks(*reader);
        }
        else
        {
            uiState->loadedSampleValid = false;
            uiState->loadedSampleError = "Unreadable audio: " + file.getFileName() + " (0 samples)";
            uiState->selectionStartSec = 0.0;
            uiState->selectionEndSec = 0.0;
        }
    }
    else
    {
        uiState->selectionStartSec = 0.0;
        uiState->selectionEndSec = 0.0;
    }
}

bool SerumFinderAudioProcessorEditor::loadSampleFile(const juce::File& file, bool autoSearch,
                                                     std::vector<float>* capturedPeaks)
{
    if (captureInProgress() || file == uiState->pendingTrashFile || !file.existsAsFile())
        return false;

    double capturedDuration = 0.0;
    if (capturedPeaks != nullptr)
    {
        // Validate the new WAV before touching the previous reference or search results.
        const auto reader = std::unique_ptr<juce::AudioFormatReader>(queryFormatManager.createReaderFor(file));
        if (reader == nullptr || reader->sampleRate <= 0.0 || reader->lengthInSamples <= 0)
            return false;
        capturedDuration = static_cast<double>(reader->lengthInSamples) / reader->sampleRate;
        if (capturedPeaks->empty())
            *capturedPeaks = readWaveformPeaks(*reader);
    }

    captureUi.error.clear();
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    ++uiState->searchGeneration;
    uiState->isSearching = false;
    uiState->favoritesView = false;
    uiState->matches.clear();
    uiState->resultsRequest = {};
    uiState->deferredSearch.reset();
    if (capturedPeaks != nullptr)
    {
        uiState->loadedSampleFile = file;
        uiState->loadedSampleDurationSec = capturedDuration;
        uiState->loadedSampleValid = true;
        uiState->loadedSamplePlayable = true;
        uiState->loadedSampleError.clear();
        uiState->loadedWaveformPeaks = std::move(*capturedPeaks);
        uiState->selectionStartSec = 0.0;
        uiState->selectionEndSec = juce::jmin(capturedDuration, kDefaultSelectionSec);
    }
    else
    {
        analyzeLoadedSampleFile(file, true);
    }

    if (!uiState->loadedSampleValid)
    {
        if (uiState->loadedSampleError.isNotEmpty())
        {
            setQueryInfo(uiState->loadedSampleError, SerumFinderAudioProcessor::UiState::InfoTone::Warning);
        }
        else
        {
            setQueryInfo("Unreadable audio: " + file.getFileName(),
                         SerumFinderAudioProcessor::UiState::InfoTone::Warning);
        }
        syncSearchControlsFromState();
        return false;
    }

    recordReference(file);
    syncSearchControlsFromState();
    if (autoSearch)
        runSearchForFile(file);
    return true;
}

void SerumFinderAudioProcessorEditor::recordReference(const juce::File& file)
{
    auto& h = uiState->refHistory;
    auto& pos = uiState->refHistoryPos;
    const auto name = pendingRefName.isNotEmpty() ? pendingRefName : file.getFileName();
    pendingRefName.clear();
    if (uiState->refNavigating || (pos >= 0 && h[static_cast<size_t>(pos)].file == file))
        return;
    if (pos >= 0)
        h.resize(static_cast<size_t>(pos + 1));  // a new reference drops the forward history
    h.push_back({ file, name, 0.0, 0.0 });
    if (h.size() > 30)
        h.erase(h.begin());
    pos = static_cast<int>(h.size()) - 1;
    saveReferenceHistory();
}

// Jump to a reference in the history: restore its selection and search with it.
void SerumFinderAudioProcessorEditor::gotoReference(int target)
{
    auto& h = uiState->refHistory;
    if (captureInProgress() || !juce::isPositiveAndBelow(target, static_cast<int>(h.size())))
        return;
    if (uiState->refHistoryPos >= 0)
    {
        auto& cur = h[static_cast<size_t>(uiState->refHistoryPos)];
        cur.start = uiState->selectionStartSec;
        cur.end = uiState->selectionEndSec;
    }
    const auto entry = h[static_cast<size_t>(target)];
    uiState->refNavigating = true;
    const bool ok = loadSampleFile(entry.file, false);
    uiState->refNavigating = false;
    if (!ok)
        return;
    uiState->refHistoryPos = target;
    if (entry.end > entry.start && entry.end <= uiState->loadedSampleDurationSec + 0.01)
    {
        uiState->selectionStartSec = entry.start;
        uiState->selectionEndSec = entry.end;
    }
    saveReferenceHistory();
    syncSearchControlsFromState();
    runSearchForFile(entry.file);
}

// Back / forward through the references, skipping any whose file is gone.
void SerumFinderAudioProcessorEditor::stepReferenceHistory(int direction)
{
    const auto& h = uiState->refHistory;
    int target = uiState->refHistoryPos + direction;
    while (juce::isPositiveAndBelow(target, static_cast<int>(h.size())) && !h[static_cast<size_t>(target)].file.existsAsFile())
        target += direction;
    gotoReference(target);
}

namespace
{
juce::File historyFile() { return sf::appDataDir().getChildFile("history.json"); }
}

void SerumFinderAudioProcessorEditor::loadReferenceHistory()
{
    if (uiState->refHistoryLoaded)
        return;
    uiState->refHistoryLoaded = true;
    const auto parsed = juce::JSON::parse(historyFile());
    if (auto* arr = parsed.getArray())
        for (const auto& v : *arr)
        {
            const juce::File f(v.getProperty("path", {}).toString());
            if (f.existsAsFile())
                uiState->refHistory.push_back({ f, v.getProperty("name", f.getFileName()).toString(),
                                                static_cast<double>(v.getProperty("start", 0.0)),
                                                static_cast<double>(v.getProperty("end", 0.0)) });
        }
}

void SerumFinderAudioProcessorEditor::saveReferenceHistory() const
{
    juce::Array<juce::var> arr;
    for (const auto& e : uiState->refHistory)
    {
        auto* o = new juce::DynamicObject();
        o->setProperty("path", e.file.getFullPathName());
        o->setProperty("name", e.name);
        o->setProperty("start", e.start);
        o->setProperty("end", e.end);
        arr.add(juce::var(o));
    }
    const auto f = historyFile();
    f.getParentDirectory().createDirectory();
    f.replaceWithText(juce::JSON::toString(juce::var(arr), false));
}

// The History tab lists the references like search results; `matches` holds them while it is open.
void SerumFinderAudioProcessorEditor::enterHistoryView()
{
    if (uiState->favoritesView)
        setFavoritesView(false);
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    uiState->savedMatches = uiState->matches;
    uiState->savedRequest = uiState->resultsRequest;
    uiState->historyView = true;
    uiState->matches.clear();
    uiState->resultsRequest = {};
    const auto& h = uiState->refHistory;
    for (auto it = h.rbegin(); it != h.rend(); ++it)  // newest first
    {
        SearchMatch m;
        m.presetName = it->name;
        m.libraryName = "Reference";
        m.path = it->file.getFullPathName();
        m.previewPath = m.path;
        m.scorePct = -2.0;
        uiState->matches.add(m);
    }
    ++uiState->searchGeneration;
    resultsListBox.deselectAllRows();
    resultsListBox.updateContent();
}

void SerumFinderAudioProcessorEditor::leaveHistoryView(bool restoreResults)
{
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    uiState->historyView = false;
    uiState->matches = restoreResults ? uiState->savedMatches : juce::Array<SearchMatch>();
    uiState->resultsRequest = restoreResults ? uiState->savedRequest : SearchRequest();
    uiState->savedMatches.clear();
    ++uiState->searchGeneration;
    resultsListBox.deselectAllRows();
    resultsListBox.updateContent();
}

void SerumFinderAudioProcessorEditor::openHistoryRow(int row)
{
    const int count = static_cast<int>(uiState->refHistory.size());
    if (captureInProgress() || !juce::isPositiveAndBelow(row, count))
        return;
    const int index = count - 1 - row;
    leaveHistoryView(false);
    switchTab(ActiveTab::Search);
    gotoReference(index);
}

bool SerumFinderAudioProcessorEditor::hasEnabledSource() const
{
    return uiState->includeSamples || uiState->includePresets;
}

void SerumFinderAudioProcessorEditor::searchFiltersChanged()
{
    if (captureInProgress())
        return;

    uiState->includeSamples = samplesToggle.getToggleState();
    uiState->includePresets = presetsToggle.getToggleState();
    uiState->excludeArps = excludeArpsToggle.getToggleState();
    uiState->deepMatch = deepToggle.getToggleState();
    for (const auto& match : uiState->matches)
    {
        if (isPathCurrentlyPlaying(match.auditionPath()))
        {
            audioProcessor.stopPreview(true);
            uiState->currentlyPlayingPath.clear();
            break;
        }
    }
    ++uiState->searchGeneration;
    uiState->isSearching = false;
    uiState->favoritesView = false;
    uiState->matches.clear();
    uiState->resultsRequest = {};
    uiState->deferredSearch.reset();
    syncSearchControlsFromState();
    if (uiState->loadedSampleValid && hasEnabledSource())
        runSearchForFile(uiState->loadedSampleFile);
}

void SerumFinderAudioProcessorEditor::runSearchForFile(const juce::File& file)
{
    if (captureInProgress() || uiState->isSearching || !file.existsAsFile() || !hasEnabledSource())
        return;

    if (uiState->loadedSampleFile != file)
    {
        loadSampleFile(file, false);
        if (!uiState->loadedSampleValid)
            return;
    }

    SearchRequest request;
    request.file = file;
    request.topK = juce::roundToInt(topKSlider.getValue());
    request.includeSamples = uiState->includeSamples;
    request.includePresets = uiState->includePresets;
    request.excludeArps = excludeArpsToggle.getToggleState();
    request.deepMatch = deepToggle.getToggleState() && uiState->includePresets;
    const double sampleDur = uiState->loadedSampleDurationSec;
    if (sampleDur > 0.0 && uiState->selectionEndSec > uiState->selectionStartSec)
    {
        request.startSec = uiState->selectionStartSec;
        request.endSec = uiState->selectionEndSec;
        request.rangeLabel = " [" + formatTimeRange(request.startSec, request.endSec, sampleDur) + "]";
    }

    uiState->excludeArps = request.excludeArps;
    uiState->topK = request.topK;
    startSearch(uiState, backend, request);
}

void SerumFinderAudioProcessorEditor::startSearch(std::shared_ptr<UiState> state, std::shared_ptr<BackendClient> client,
                                                  SearchRequest request, juce::String action)
{
    const auto prefix = action.isEmpty() ? juce::String() : action + " — ";
    state->isSearching = true;
    const auto generation = ++state->searchGeneration;
    // Don't query against pre-write state if the user requests a new search during a result action.
    if (state->resultActionPending)
    {
        state->deferredSearch = std::move(request);
        state->queryInfoText = "Waiting for result action before searching…";
        state->queryInfoTone = UiState::InfoTone::Muted;
        if (auto* editor = editorForState(state))
            editor->syncSearchControlsFromState();
        return;
    }
    state->queryInfoText = prefix + "Searching: " + request.file.getFileName() + request.rangeLabel + "…";
    state->queryInfoTone = UiState::InfoTone::Muted;
    if (auto* editor = editorForState(state))
        editor->syncSearchControlsFromState();

    if (!juce::Thread::launch([state, client, request, prefix, generation] {
        if (prefix.isEmpty())
            client->ensureBackendStarted();
        juce::Array<SearchMatch> results;
        int indexedTotal = 0;
        juce::String error;
        const bool ok = client->searchAudioFile(request, results, indexedTotal, error);

        juce::MessageManager::callAsync([state, ok, results = std::move(results), indexedTotal, error, request, prefix, generation]() mutable {
            if (state->searchGeneration != generation)
                return;
            state->isSearching = false;
            auto* editor = editorForState(state);
            if (!ok)
            {
                state->queryInfoText = prefix + "Search error: " + error;
                state->queryInfoTone = UiState::InfoTone::Danger;
            }
            else
            {

                state->favoritesView = false;
                state->matches = std::move(results);
                state->resultsRequest = request;
                state->queryInfoTone = UiState::InfoTone::Muted;
                if (state->matches.isEmpty())
                    state->queryInfoText = prefix + (indexedTotal == 0 ? "No searchable items. Add and index roots in Libraries & Indexer."
                                                                     : "No matches for the selected sources and filters.");
                else
                    state->queryInfoText = prefix + "Top " + juce::String(state->matches.size())
                                           + " timbre matches for " + request.file.getFileName() + request.rangeLabel;
                if (editor != nullptr)
                    editor->resultsListBox.deselectAllRows();
            }
            if (editor != nullptr)
                editor->syncSearchControlsFromState();
        });
    }))
    {
        state->isSearching = false;
        state->queryInfoText = prefix + "Could not start search.";
        state->queryInfoTone = UiState::InfoTone::Danger;
        if (auto* editor = editorForState(state))
            editor->syncSearchControlsFromState();
    }
}

bool SerumFinderAudioProcessorEditor::startDeferredSearch(const std::shared_ptr<UiState>& state,
                                                         const std::shared_ptr<BackendClient>& client)
{
    if (!state->deferredSearch)
        return false;

    auto request = std::move(*state->deferredSearch);
    state->deferredSearch.reset();
    startSearch(state, client, std::move(request));
    return true;
}

void SerumFinderAudioProcessorEditor::populateLocalDefaults()
{
#if JUCE_MAC
    const juce::File sysPlugs("/Library/Audio/Plug-Ins");
    const juce::File usrPlugs = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                                    .getChildFile("Library/Audio/Plug-Ins");

    if (s2PluginEdit.isEmpty())
    {
        const juce::Array<juce::File> s2Candidates {
            sysPlugs.getChildFile("VST3/Serum2.vst3"),
            sysPlugs.getChildFile("VST3/Xfer/Serum2.vst3"),
            usrPlugs.getChildFile("VST3/Serum2.vst3"),
            usrPlugs.getChildFile("VST3/Xfer/Serum2.vst3")
        };
        for (const auto& c : s2Candidates)
        {
            if (c.exists())
            {
                s2PluginEdit.setText(c.getFullPathName(), false);
                break;
            }
        }
    }

    const juce::File sysPresets("/Library/Audio/Presets/Xfer Records");
    const juce::File usrPresets = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                                      .getChildFile("Library/Audio/Presets/Xfer Records");
    const juce::File docs = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);

    auto checkMacLib = [&](const juce::String& name, const juce::String& sub) {
        const juce::Array<juce::File> dirs {
            sysPresets.getChildFile(sub).getChildFile("Presets"),
            usrPresets.getChildFile(sub).getChildFile("Presets"),
            docs.getChildFile("Xfer").getChildFile(sub).getChildFile("Presets")
        };
        for (const auto& d : dirs)
        {
            if (d.isDirectory())
            {
                addOrUpdateLibrary(name, "preset", d.getFullPathName(), true);
                return;
            }
        }
    };

    checkMacLib("Serum 2 Presets", "Serum 2 Presets");
#else
    auto progFiles = juce::File::getSpecialLocation(juce::File::globalApplicationsDirectory);
    auto commonVst3 = progFiles.getChildFile("Common Files").getChildFile("VST3");

    if (s2PluginEdit.isEmpty())
    {
        juce::Array<juce::File> s2Candidates {
            commonVst3.getChildFile("Serum2.vst3"),
            commonVst3.getChildFile("Xfer").getChildFile("Serum2.vst3")
        };
        for (const auto& c : s2Candidates)
        {
            if (c.exists())
            {
                s2PluginEdit.setText(c.getFullPathName(), false);
                break;
            }
        }
    }

    auto docs = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);
    auto oneDriveDocs = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                            .getChildFile("OneDrive")
                            .getChildFile("Documents");

    auto checkDocsLib = [&](const juce::String& name, const juce::String& sub) {
        auto d1 = docs.getChildFile("Xfer").getChildFile(sub).getChildFile("Presets");
        if (d1.isDirectory())
        {
            addOrUpdateLibrary(name, "preset", d1.getFullPathName(), true);
            return;
        }
        auto d2 = oneDriveDocs.getChildFile("Xfer").getChildFile(sub).getChildFile("Presets");
        if (d2.isDirectory())
            addOrUpdateLibrary(name, "preset", d2.getFullPathName(), true);
    };

    checkDocsLib("Serum 2 Presets", "Serum 2 Presets");
#endif
}

void SerumFinderAudioProcessorEditor::addOrUpdateLibrary(
    const juce::String& name, const juce::String& source, const juce::String& path, bool enabled)
{
    auto cleanPath = path.trim();
    if (cleanPath.isEmpty())
        return;

    const juce::String sourceType = source == "sample" ? "sample" : "preset";
    for (const auto& existing : libraries)
    {
        if (existing.source == sourceType && juce::File(existing.path) == juce::File(cleanPath))
            return;
    }

    LibraryEntry entry;
    entry.name = name.trim().isNotEmpty() ? name.trim() : juce::File(cleanPath).getFileName();
    entry.source = sourceType;
    entry.path = cleanPath;
    entry.enabled = enabled;
    libraries.add(entry);
    librariesListBox.updateContent();
    librariesListBox.repaint();
}

void SerumFinderAudioProcessorEditor::addExistingFolderInteractive()
{
    const auto startDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);
    fileChooser = std::make_unique<juce::FileChooser>("Add Library Folder", startDir, "*");
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                             [safeThis](const juce::FileChooser& fc) {
                                 const auto folder = fc.getResult();
                                 if (safeThis == nullptr || !folder.isDirectory())
                                     return;
                                 safeThis->folderScanPending = true;
                                 safeThis->refreshIndexStatusDisplay();
                                 safeThis->indexStatsLabel.setText("Checking folder for samples and presets...", juce::dontSendNotification);
                                 juce::Thread::launch([safeThis, folder] {
                                     const auto found = sd::scanLibraryFolder(folder, true);
                                     juce::MessageManager::callAsync([safeThis, folder, found] {
                                         if (safeThis == nullptr)
                                             return;
                                         safeThis->folderScanPending = false;
                                         safeThis->refreshIndexStatusDisplay();
                                         if (found.samples > 0)
                                             safeThis->addOrUpdateLibrary(folder.getFileName(), "sample", folder.getFullPathName(), true);
                                         if (found.presets > 0)
                                             safeThis->addOrUpdateLibrary(folder.getFileName(), "preset", folder.getFullPathName(), true);
                                         safeThis->indexStatsLabel.setText(found.samples > 0 || found.presets > 0
                                             ? "Save Paths or Start / Resume Indexing to apply changes."
                                             : "No supported audio samples or Serum presets found in that folder.", juce::dontSendNotification);
                                     });
                                 });
                             });
}

void SerumFinderAudioProcessorEditor::createNewFolderInteractive()
{
    auto startDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("Xfer");
    if (!startDir.isDirectory())
        startDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);

    fileChooser = std::make_unique<juce::FileChooser>("Choose Parent Folder for New Preset Library", startDir, "*");
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                             [safeThis](const juce::FileChooser& fc) {
                                 if (safeThis == nullptr)
                                     return;
                                 auto parentDir = fc.getResult();
                                 if (!parentDir.isDirectory())
                                     return;

                                 auto* aw = new juce::AlertWindow(
                                     "Create New Preset Folder",
                                     "Folder will be created inside:\n" + parentDir.getFullPathName(),
                                     juce::MessageBoxIconType::QuestionIcon);
                                 aw->addTextEditor("folderName", "Custom Serum Presets", "New folder name:");
                                 aw->addButton("Create", 1, juce::KeyPress(juce::KeyPress::returnKey));
                                 aw->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));

                                 juce::Component::SafePointer<juce::AlertWindow> safeAw(aw);
                                 aw->enterModalState(
                                     true,
                                     juce::ModalCallbackFunction::create([safeThis, safeAw, parentDir](int result) {
                                         if (result != 1 || safeThis == nullptr || safeAw == nullptr)
                                             return;
                                         auto name = safeAw->getTextEditorContents("folderName").trim();
                                         if (name.isEmpty())
                                             return;
                                         auto newDir = parentDir.getChildFile(name);
                                         if (!newDir.createDirectory())
                                         {
                                             safeThis->indexStatsLabel.setText("Failed to create folder: " + newDir.getFullPathName(),
                                                                               juce::dontSendNotification);
                                             return;
                                         }
                                         safeThis->addOrUpdateLibrary(name, "preset", newDir.getFullPathName(), true);
                                         safeThis->indexStatsLabel.setText("Save Paths or Start / Resume Indexing to apply changes.", juce::dontSendNotification);
                                     }),
                                     true);
                             });
}

void SerumFinderAudioProcessorEditor::toggleLibraryEnabled(int row, bool enabled)
{
    if (row >= 0 && row < libraries.size())
    {
        libraries.getReference(row).enabled = enabled;
        librariesListBox.updateContent();
        indexStatsLabel.setText("Save Paths or Start / Resume Indexing to apply changes.", juce::dontSendNotification);
    }
}

void SerumFinderAudioProcessorEditor::removeLibraryAtRow(int row)
{
    if (row >= 0 && row < libraries.size())
    {
        libraries.remove(row);
        librariesListBox.updateContent();
        librariesListBox.repaint();
        indexStatsLabel.setText("Root removed from the list. Save Paths to apply; files are kept.", juce::dontSendNotification);
    }
}

void SerumFinderAudioProcessorEditor::loadConfigAsync()
{
    if (configRequestPending || indexStartPending)
        return;
    configRequestPending = true;
    refreshIndexStatusDisplay();
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, aliveFlag = alive, client = backend] {
        if (!aliveFlag->load(std::memory_order_acquire))
            return;
        juce::var cfg;
        const bool ok = client->getConfig(cfg);

        juce::MessageManager::callAsync([safeThis, cfg, ok] {
            if (safeThis == nullptr)
                return;
            safeThis->configRequestPending = false;
            safeThis->refreshIndexStatusDisplay();
            if (!ok)
                return;
            safeThis->configLoaded = true;
            if (auto* obj = cfg.getDynamicObject())
            {
                auto s2p = obj->getProperty("serum2_plugin_path").toString();
                if (obj->hasProperty("serum2_plugin_path"))
                    safeThis->s2PluginEdit.setText(s2p, false);

                if (auto* libs = obj->getProperty("preset_libraries").getArray())
                {
                    // Respect the saved list from config.json (do not re-add deleted defaults).
                    safeThis->libraries.clear();
                    for (const auto& item : *libs)
                    {
                        if (auto* lib = item.getDynamicObject(); lib != nullptr
                            && lib->getProperty("synth").toString() != "serum1")
                        {
                            safeThis->addOrUpdateLibrary(
                                lib->getProperty("name").toString(),
                                lib->getProperty("source").toString(),
                                lib->getProperty("path").toString(),
                                lib->hasProperty("enabled") ? static_cast<bool>(lib->getProperty("enabled")) : true);
                        }
                    }
                    safeThis->librariesListBox.updateContent();
                    safeThis->librariesListBox.repaint();
                }
            }
        });
    });
}

void SerumFinderAudioProcessorEditor::autoDetectPathsAsync()
{
    populateLocalDefaults();
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, aliveFlag = alive, client = backend] {
        if (!aliveFlag->load(std::memory_order_acquire))
            return;
        juce::var detected;
        if (!client->detectPaths(detected))
            return;

        juce::MessageManager::callAsync([safeThis, detected] {
            if (safeThis == nullptr)
                return;
            if (auto* obj = detected.getDynamicObject())
            {
                auto s2p = obj->getProperty("serum2_plugin_path").toString();
                if (s2p.isNotEmpty()) safeThis->s2PluginEdit.setText(s2p, false);
                if (auto* libs = obj->getProperty("preset_libraries").getArray())
                {
                    for (const auto& item : *libs)
                    {
                        if (auto* lib = item.getDynamicObject(); lib != nullptr
                            && lib->getProperty("synth").toString() != "serum1")
                        {
                            safeThis->addOrUpdateLibrary(
                                lib->getProperty("name").toString(),
                                lib->getProperty("source").toString(),
                                lib->getProperty("path").toString(),
                                true);
                        }
                    }
                }
                safeThis->indexStatsLabel.setText("Auto-detected paths. Click Save Paths.", juce::dontSendNotification);
            }
        });
    });
}

juce::var SerumFinderAudioProcessorEditor::makeConfigPayload() const
{
    auto* root = new juce::DynamicObject();
    root->setProperty("serum2_plugin_path", s2PluginEdit.getText().trim());

    juce::Array<juce::var> libs;
    for (const auto& entry : libraries)
    {
        if (entry.path.trim().isEmpty())
            continue;
        auto* l = new juce::DynamicObject();
        l->setProperty("name", entry.name);
        l->setProperty("synth", "serum2");
        l->setProperty("source", entry.source);
        l->setProperty("path", entry.path.trim());
        l->setProperty("enabled", entry.enabled);
        libs.add(juce::var(l));
    }
    root->setProperty("preset_libraries", libs);

    return juce::var(root);
}

void SerumFinderAudioProcessorEditor::saveConfigAsync()
{
    if (isIndexing || configRequestPending || indexStartPending)
        return;
    auto payload = makeConfigPayload();
    configRequestPending = true;
    refreshIndexStatusDisplay();
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, aliveFlag = alive, client = backend, payload] {
        if (!aliveFlag->load(std::memory_order_acquire))
            return;
        client->ensureBackendStarted();
        juce::String err;
        bool ok = client->saveConfig(payload, err);
        juce::MessageManager::callAsync([safeThis, ok, err] {
            if (safeThis == nullptr)
                return;
            safeThis->configRequestPending = false;
            if (ok)
                safeThis->configLoaded = true;
            safeThis->refreshIndexStatusDisplay();
            safeThis->indexStatsLabel.setText(ok ? "Saved library paths." : ("Save failed: " + err),
                                              juce::dontSendNotification);
        });
    });
}

void SerumFinderAudioProcessorEditor::startIndexingAsync()
{
    if (isIndexing || configRequestPending)
        return;

    auto payload = makeConfigPayload();
    const bool retryFailed = retryFailedToggle.getToggleState();
    indexStartPending = true;
    indexProgressValue = -1.0;
    indexStatsLabel.setText("Starting indexer...", juce::dontSendNotification);
    setIndexRunning(true);
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, aliveFlag = alive, client = backend, payload, retryFailed] {
        if (!aliveFlag->load(std::memory_order_acquire))
            return;
        client->ensureBackendStarted();
        juce::String err;
        const bool ok = client->saveConfig(payload, err) && client->startIndexing(retryFailed, err);
        juce::MessageManager::callAsync([safeThis, ok, err] {
            if (safeThis == nullptr)
                return;
            safeThis->indexStartPending = false;
            if (!ok)
            {
                safeThis->indexProgressValue = 0.0;
                safeThis->setIndexRunning(false);
                safeThis->indexStatsLabel.setText("Could not start indexing: " + err, juce::dontSendNotification);
                return;
            }
            safeThis->configLoaded = true;
            safeThis->refreshIndexStatusDisplay();
            safeThis->pollIndexStatusAsync();
        });
    });
}

void SerumFinderAudioProcessorEditor::setIndexRunning(bool running)
{
    isIndexing = running;
    refreshIndexStatusDisplay();
}

void SerumFinderAudioProcessorEditor::refreshIndexStatusDisplay()
{
    const bool canEdit = !isIndexing && !configRequestPending && !folderScanPending;
    juce::Component* pathControls[] = { &s2PluginEdit, &s2PluginBrowse, &librariesListBox,
                                       &addFolderBtn, &createLibBtn, &detectPathsBtn, &saveConfigBtn };
    for (auto* control : pathControls)
        control->setEnabled(canEdit);
    startIndexBtn.setEnabled(canEdit);
    stopIndexBtn.setEnabled(isIndexing && !indexStartPending);
    retryFailedToggle.setEnabled(canEdit);
    scanStatusLabel.setVisible(isIndexing);
    ongoingProgressBar.setVisible(isIndexing);
    ongoingProgress = indexProgressValue;
    if (indexStartPending)
        scanStatusLabel.setText("Starting indexer...", juce::dontSendNotification);
}

void SerumFinderAudioProcessorEditor::stopIndexingAsync()
{
    juce::Thread::launch([aliveFlag = alive, client = backend] {
        if (!aliveFlag->load(std::memory_order_acquire))
            return;
        juce::String err;
        client->stopIndexing(err);
    });
}

// "about 12 min left" from the backend's eta_seconds (void / missing: still measuring, 0: saving)
static juce::String formatIndexEta(const juce::var& etaSeconds)
{
    if (etaSeconds.isVoid() || etaSeconds.isUndefined())
        return "estimating time left...";
    const int sec = static_cast<int>(etaSeconds);
    if (sec <= 0)
        return "almost done, saving the index...";
    if (sec < 60)
        return "less than a minute left";
    const int minutes = (sec + 59) / 60;
    if (minutes < 60)
        return "about " + juce::String(minutes) + " min left";
    const int h = minutes / 60, m = minutes % 60;
    return "about " + juce::String(h) + " h" + (m > 0 ? " " + juce::String(m) + " min" : juce::String()) + " left";
}

void SerumFinderAudioProcessorEditor::pollIndexStatusAsync()
{
    if (indexStartPending || pollBusy->exchange(true))
        return;
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, client = backend, busy = pollBusy] {
        juce::var status;
        const bool ok = client->getIndexStatus(status);
        busy->store(false);
        if (!ok)
            return;

        juce::MessageManager::callAsync([safeThis, status] {
            if (safeThis == nullptr || safeThis->indexStartPending)
                return;
            if (auto* obj = status.getDynamicObject())
            {
                safeThis->indexStatusLoaded = true;
                const bool wasIndexing = safeThis->isIndexing;
                bool running = static_cast<bool>(obj->getProperty("running"));
                int total = static_cast<int>(obj->getProperty("total"));
                int indexed = static_cast<int>(obj->getProperty("indexed"));
                int rendered = static_cast<int>(obj->getProperty("rendered"));
                int failed = static_cast<int>(obj->getProperty("failed"));
                int pending = static_cast<int>(obj->getProperty("pending"));
                auto cur = obj->getProperty("current_preset").toString();

                const bool scanning = running && cur.startsWithIgnoreCase("Scanning");
                const auto counts = juce::String(indexed) + " / " + juce::String(total) + " searchable";
                safeThis->indexProgressValue = scanning || (running && total == 0) ? -1.0
                    : total > 0 ? juce::jlimit(0.0, 1.0, (double) (indexed + failed) / (double) total) : 0.0;
                safeThis->setIndexRunning(running);

                const auto progressText = scanning ? cur : running ? juce::String("Indexing: ") + formatIndexEta(obj->getProperty("eta_seconds")) + "  |  " + counts
                                                             : juce::String("Idle  |  ") + counts;
                safeThis->scanStatusLabel.setText(progressText, juce::dontSendNotification);
                if (!safeThis->configRequestPending)
                    safeThis->indexStatsLabel.setText(
                        progressText + "  |  " + juce::String(rendered) + " rendered  |  "
                            + juce::String(pending) + " pending  |  " + juce::String(failed) + " failed",
                        juce::dontSendNotification);

                if (auto* logs = obj->getProperty("logs").getArray())
                {
                    juce::String joined;
                    for (const auto& l : *logs)
                        joined += l.toString() + "\n";
                    if (joined != safeThis->indexLogBox.getText())
                    {
                        safeThis->indexLogBox.setText(joined, false);
                        safeThis->indexLogBox.moveCaretToEnd();
                    }
                }

                if (wasIndexing && !running)
                    safeThis->updateBackendHealthAsync();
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
