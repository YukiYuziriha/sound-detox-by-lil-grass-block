#include "PluginEditor.h"
#include "SFLogo.h"
#include "SFAbout.h"
#include <cmath>

namespace
{
// Active palette, shared by every row component in this file. Switched by the header toggle
// and persisted in %APPDATA%/SerumFinder/ui.json (same setting as SerumFinderSetup.exe).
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
#define kRowSelected (gPal.surfaceAlt.overlaidWith(gPal.accent.withAlpha(0.18f)))
#define kAccent      (gPal.accent)
#define kAccentGreen (gPal.success)
#define kTextMain    (gPal.text)
#define kTextMuted   (gPal.muted)

constexpr double kDefaultSelectionSec = 2.0;
constexpr double kMinSelectionSec = 0.5;
constexpr double kMaxSelectionSec = 20.0;
constexpr double kLongAudioHintThresholdSec = 60.0;
constexpr int kRecordBtnWidth = 150;  // "Record PC Audio" / "Record" button, top-left corner of the drop zone
constexpr int kPauseBtnWidth = 96;    // yellow Pause / Resume right of it, only while recording
constexpr int kRecordSourceBtnWidth = 24;  // desktop app: arrow that picks the device to record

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
            g.setColour(isHovered ? gPal.accent : gPal.surface.overlaidWith(gPal.border.withAlpha(0.6f)));
            g.fillRoundedRectangle(b, 4.0f);
            g.setColour(isHovered ? gPal.accentText : gPal.text);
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
        addAndMakeVisible(playHighBtn);
        addAndMakeVisible(playLowBtn);
        addAndMakeVisible(folderBtn);
        addAndMakeVisible(dragHandle);

        playHighBtn.setRegisterArrow(+1);
        playLowBtn.setRegisterArrow(-1);
        playHighBtn.onClick = [this] { owner.playMatchRegisterAtRow(rowIndex, false); };
        playLowBtn.onClick = [this] { owner.playMatchRegisterAtRow(rowIndex, true); };
        folderBtn.onClick = [this] { owner.revealMatchAtRow(rowIndex); };
    }

    void update(int row, const SearchMatch& match, bool selected)
    {
        rowIndex = row;
        currentMatch = match;
        isSelected = selected;
        const bool hasHigh = match.previewMidPath.isNotEmpty();
        const bool hasLow = match.previewLowPath.isNotEmpty() && juce::File(match.previewLowPath).existsAsFile();
        playHighBtn.setEnabled(hasHigh);
        playLowBtn.setEnabled(hasLow);
        playHighBtn.setPlaying(owner.isPathCurrentlyPlaying(match.previewMidPath));
        playLowBtn.setPlaying(hasLow && owner.isPathCurrentlyPlaying(match.previewLowPath));
        // Outline the register the search matched, but only when there is a real choice.
        playHighBtn.setRecommended(hasLow && !match.recommendedLow);
        playLowBtn.setRecommended(hasLow && match.recommendedLow);
        const juce::String closest = "\nClosest to your sound (double-click the row plays it)";
        playHighBtn.setTooltip("Play the high register (C4)" + juce::String(hasLow && !match.recommendedLow ? closest : ""));
        playLowBtn.setTooltip(hasLow ? "Play the low register (C2)" + juce::String(match.recommendedLow ? closest : "")
                                     : "No low-register preview for this preset. Re-index the library to create it.");
        juce::String tip = match.presetName + "\n" + match.presetPath;
        if (match.alsoInText.isNotEmpty())
            tip += "\nAlso in: " + match.alsoInText;
        setTooltip(tip);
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
        juce::Colour rankCol = gPal.faint;
        if (rankNum == 1)
            rankCol = gPal.success;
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
        g.setColour(isS2 ? gPal.serum2 : gPal.serum1);
        g.fillRoundedRectangle(badgeArea.toFloat(), 4.0f);
        g.setColour(juce::Colours::white);
        g.setFont(11.5f);
        g.drawText(isS2 ? "S2" : "S1", badgeArea, juce::Justification::centred);

        auto scoreArea = bounds.removeFromRight(68).reduced(4, 6);
        auto btnReserve = bounds.removeFromRight(224);  // play high / low, Folder, Drag (see resized)
        juce::ignoreUnused(btnReserve);

        const float pctFrac = juce::jlimit(0.0f, 1.0f, static_cast<float>(currentMatch.scorePct / 100.0));
        g.setColour(rankNum == 1 ? kAccentGreen : (rankNum <= 3 ? kAccent : kTextMain));
        g.setFont(juce::Font(juce::FontOptions(13.0f, juce::Font::bold)));
        g.drawText(juce::String(currentMatch.scorePct, 1) + "%",
                   scoreArea.removeFromTop(20), juce::Justification::centredRight);

        auto barBg = scoreArea.removeFromBottom(6).toFloat();
        g.setColour(gPal.bg.overlaidWith(gPal.border.withAlpha(0.5f)));
        g.fillRoundedRectangle(barBg, 3.0f);
        g.setColour(rankNum == 1 ? kAccentGreen : kAccent);
        g.fillRoundedRectangle(barBg.withWidth(barBg.getWidth() * pctFrac), 3.0f);

        auto textArea = bounds.reduced(6, 4);
        auto titleRow = textArea.removeFromTop(19);
        if (currentMatch.duplicateCount > 0)
        {
            const juce::String dupText = "+" + juce::String(currentMatch.duplicateCount);
            auto dupPill = titleRow.removeFromRight(30).reduced(0, 2);
            g.setColour(gPal.accent.withAlpha(0.18f));
            g.fillRoundedRectangle(dupPill.toFloat(), 4.0f);
            g.setColour(gPal.accent);
            g.setFont(juce::Font(juce::FontOptions(10.5f, juce::Font::bold)));
            g.drawText(dupText, dupPill, juce::Justification::centred);
            titleRow.removeFromRight(4);
        }
        g.setColour(kTextMain);
        g.setFont(juce::Font(juce::FontOptions(13.5f, juce::Font::bold)));
        g.drawText(currentMatch.presetName, titleRow, juce::Justification::centredLeft, true);

        g.setColour(kTextMuted);
        g.setFont(11.5f);
        const juce::String subText = currentMatch.alsoInText.isNotEmpty()
                                         ? ("also in: " + currentMatch.alsoInText + "  |  " + currentMatch.libraryName + "  |  " + currentMatch.presetPath)
                                         : (currentMatch.libraryName + "  |  " + currentMatch.presetPath);
        g.drawText(subText, textArea, juce::Justification::centredLeft, true);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(6, 8);
        area.removeFromRight(72); // space for score text + bar
        dragHandle.setBounds(area.removeFromRight(60).reduced(2, 0));
        folderBtn.setBounds(area.removeFromRight(56).reduced(2, 0));
        playLowBtn.setBounds(area.removeFromRight(46).reduced(2, 0));
        playHighBtn.setBounds(area.removeFromRight(46).reduced(2, 0));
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

    PlayPauseButton playHighBtn;
    PlayPauseButton playLowBtn;
    juce::TextButton folderBtn { "Folder" };
    DragHandleComponent dragHandle;
};

class SerumFinderAudioProcessorEditor::LibraryRowComponent : public juce::Component
{
public:
    explicit LibraryRowComponent(SerumFinderAudioProcessorEditor& ownerRef)
        : owner(ownerRef)
    {
        addAndMakeVisible(enabledToggle);
        addAndMakeVisible(synthBtn);
        addAndMakeVisible(removeBtn);

        enabledToggle.onClick = [this] { owner.toggleLibraryEnabled(rowIndex, enabledToggle.getToggleState()); };
        synthBtn.onClick = [this] { owner.toggleLibrarySynth(rowIndex); };
        removeBtn.onClick = [this] { owner.removeLibraryAtRow(rowIndex); };
        removeBtn.getProperties().set(sf::kRole, sf::kDanger);
    }

    void update(int row, const LibraryEntry& entry)
    {
        rowIndex = row;
        current = entry;
        enabledToggle.setToggleState(entry.enabled, juce::dontSendNotification);
        const bool isS2 = (entry.synth == "serum2");
        synthBtn.setButtonText(isS2 ? "S2" : "S1");
        synthBtn.setColour(juce::TextButton::buttonColourId, isS2 ? gPal.serum2 : gPal.serum1);
        synthBtn.setColour(juce::TextButton::textColourOffId, juce::Colours::white);
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        auto b = getLocalBounds().reduced(2, 1);
        g.setColour(kRowBg);
        g.fillRoundedRectangle(b.toFloat(), 4.0f);

        auto textArea = b.withTrimmedLeft(72).withTrimmedRight(36).reduced(6, 2);
        g.setColour(current.enabled ? kTextMain : kTextMuted);
        g.setFont(juce::Font(juce::FontOptions(12.5f, juce::Font::bold)));
        g.drawText(current.name + "  |  " + current.path, textArea, juce::Justification::centredLeft, true);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(6, 4);
        enabledToggle.setBounds(area.removeFromLeft(26));
        synthBtn.setBounds(area.removeFromLeft(36).reduced(2, 1));
        removeBtn.setBounds(area.removeFromRight(28).reduced(1, 1));
    }

private:
    SerumFinderAudioProcessorEditor& owner;
    int rowIndex { -1 };
    LibraryEntry current;
    juce::ToggleButton enabledToggle;
    juce::TextButton synthBtn { "S1" };
    juce::TextButton removeBtn { "X" };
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

// Compact logo (icon + SERUM FINDER) in the header; clicking it opens the About panel
// (version, credits, Telegram channel and GitHub links).
class SerumFinderAudioProcessorEditor::BrandButton : public juce::Button
{
public:
    BrandButton() : juce::Button("About Serum Finder")
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        setTooltip("About Serum Finder");
    }

    void paintButton(juce::Graphics& g, bool highlighted, bool down) override
    {
        auto b = getLocalBounds().toFloat();
        if (highlighted || down)
        {
            g.setColour(gPal.surfaceAlt.withAlpha(down ? 1.0f : 0.8f));
            g.fillRoundedRectangle(b, 7.0f);
        }
        logo->drawInline(g, b.reduced(kPad).withSizeKeepingCentre(b.getWidth() - kPad * 2.0f, kLogoH), gPal.dark);
    }

    // Width that fits the logo at the header's height (used by the editor's resized()).
    int preferredWidth() const { return (int) std::ceil(logo->inlineWidthForHeight(kLogoH) + kPad * 2.0f + 4.0f); }

private:
    static constexpr float kLogoH = 28.0f, kPad = 3.0f;
    juce::SharedResourcePointer<sf::Logo> logo;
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
        g.fillRoundedRectangle(waveBox, 6.0f);
        g.setColour(gPal.border);
        g.drawRoundedRectangle(waveBox.reduced(0.5f), 6.0f, 1.0f);

        auto state = owner.uiState;
        if (state == nullptr || state->loadedSampleDurationSec <= 0.0)
            return;

        const double dur = state->loadedSampleDurationSec;
        const auto track = trackBounds();
        if (track.getWidth() <= 4.0f)
            return;

        // Top rail background bar (always visible even while drawing a new selection)
        const float railCy = 1.0f + (kTopRailH - 1.0f) * 0.5f;
        g.setColour(gPal.border.withAlpha(0.45f));
        g.fillRoundedRectangle(track.getX(), railCy - 1.5f, track.getWidth(), 3.0f, 1.5f);

        auto drawWaveformBars = [&](float hlX1, float hlX2, bool highlightRange, juce::Colour hlColour) {
            const auto& peaks = state->loadedWaveformPeaks;
            if (peaks.empty())
                return;

            const int nBars = static_cast<int>(peaks.size());
            const float barW = track.getWidth() / static_cast<float>(nBars);
            const float rectW = juce::jmax(1.2f, barW - 1.2f);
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
                const juce::Rectangle<float> r(x, midY - h * 0.5f, rectW, h);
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
                g.fillRoundedRectangle(draftRect, 3.0f);
            }

            drawWaveformBars(draftX1, draftX2, hasDraftSpan, draftCol);

            if (hasDraftSpan)
            {
                g.setColour(draftCol.withAlpha(0.95f));
                g.drawRect(draftRect, 1.5f);

                const juce::String badge = draftValid
                    ? formatTimeRange(draftStartSec, draftEndSec, dur)
                    : (formatTimeRange(draftStartSec, draftEndSec, dur) + "  (min " + juce::String(minLen, 1) + "s)");
                const auto font = juce::Font(juce::FontOptions(11.0f, juce::Font::bold));
                const float tw = juce::GlyphArrangement::getStringWidth(font, badge) + 12.0f;
                const float targetCx = (draftX1 + draftX2) * 0.5f;
                const float cx = juce::jlimit(track.getX() + tw * 0.5f, track.getRight() - tw * 0.5f, targetCx);
                auto pill = juce::Rectangle<float>(cx - tw * 0.5f, track.getY() + 2.0f, tw, 17.0f);
                g.setColour(gPal.bg.withAlpha(0.88f));
                g.fillRoundedRectangle(pill, 4.0f);
                g.setColour(draftValid ? gPal.border : gPal.warning.withAlpha(0.8f));
                g.drawRoundedRectangle(pill, 4.0f, 1.0f);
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
        g.setColour(gPal.accent.withAlpha(0.16f));
        g.fillRoundedRectangle(selRect, 3.0f);

        // Waveform bars batched into two RectangleLists (brighter inside selected fragment)
        drawWaveformBars(selX1, selX2, true, gPal.accent);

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
        g.drawRect(selRect, 1.4f);

        constexpr float handleW = 7.0f;
        auto leftHandle = juce::Rectangle<float>(selX1 - handleW, track.getY(), handleW, track.getHeight());
        auto rightHandle = juce::Rectangle<float>(selX2, track.getY(), handleW, track.getHeight());

        auto drawHandle = [&](juce::Rectangle<float> hr, bool active, bool leftSide) {
            g.setColour(active ? gPal.accent.brighter(0.18f) : gPal.accent);
            g.fillRoundedRectangle(hr, 2.5f);
            g.setColour(gPal.accentText);
            const float gx = hr.getCentreX() + (leftSide ? -0.3f : 0.3f);
            g.fillRect(gx - 0.6f, hr.getCentreY() - 6.0f, 1.2f, 12.0f);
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
        g.fillRoundedRectangle(topHandle, 4.0f);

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
            const auto font = juce::Font(juce::FontOptions(11.0f, juce::Font::bold));
            const float tw = juce::GlyphArrangement::getStringWidth(font, badge) + 12.0f;
            const float targetCx = isScrub ? xForTime(scrubTimeSec, dur, track) : (selX1 + selX2) * 0.5f;
            const float cx = juce::jlimit(track.getX() + tw * 0.5f, track.getRight() - tw * 0.5f, targetCx);
            auto pill = juce::Rectangle<float>(cx - tw * 0.5f, track.getY() + 2.0f, tw, 17.0f);
            g.setColour(gPal.bg.withAlpha(0.88f));
            g.fillRoundedRectangle(pill, 4.0f);
            g.setColour(gPal.border);
            g.drawRoundedRectangle(pill, 4.0f, 1.0f);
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
    : AudioProcessorEditor(&p), audioProcessor(p), uiState(p.getUiState())
{
    queryFormatManager.registerBasicFormats();
    static bool themePreferenceLoaded = false;
    if (!themePreferenceLoaded)
    {
        themePreferenceLoaded = true;
        gPal = sf::loadDarkPreference() ? sf::makeDarkPalette() : sf::makeLightPalette();
    }
    liveEditors().add(this);
    lookAndFeel.setDark(gPal.dark);
    setLookAndFeel(&lookAndFeel);
    themeToggle.onClick = [this] { setDarkTheme(!gPal.dark); };
    addAndMakeVisible(themeToggle);
    // Must exist before setSize(): setSize() calls resized(), which lays out brandButton.
    brandButton = std::make_unique<BrandButton>();
    brandButton->onClick = [this] { showAbout(true); };
    addAndMakeVisible(*brandButton);
    infoButton.onClick = [this] { showAbout(true); };
    addAndMakeVisible(infoButton);
    setSize(juce::jlimit(680, 2200, uiState->editorWidth), juce::jlimit(480, 1200, uiState->editorHeight));
    setResizable(true, true);
    setResizeLimits(680, 480, 2200, 1200);

    // Header

    statusLabel.setText(uiState->statusText, juce::dontSendNotification);
    statusLabel.setColour(juce::Label::textColourId, colourForTone(uiState->statusTone));
    statusLabel.setJustificationType(juce::Justification::centredLeft);
    statusLabel.setMinimumHorizontalScale(1.0f);  // truncate with "..." rather than squash
    addAndMakeVisible(statusLabel);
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
    restartBackendBtn.setTooltip("Force-restart the Serum Finder backend");
    restartBackendBtn.onClick = [this] { restartBackendAsync(); };
    addChildComponent(restartBackendBtn);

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
                                         loadSampleFile(f, true);
                                 });
    };
    addAndMakeVisible(browseAudioBtn);

    inputPlayPauseBtn.onClick = [this] {
        if (uiState->loadedSampleFile.existsAsFile())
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
    longAudioHintLabel.setFont(juce::Font(juce::FontOptions(11.5f)));
    longAudioHintLabel.setJustificationType(juce::Justification::centredLeft);
    longAudioHintLabel.setMinimumHorizontalScale(0.75f);
    addChildComponent(longAudioHintLabel);

    clearInputBtn.onClick = [this] { clearLoadedSample(); };
    clearInputBtn.setEnabled(false);
    addAndMakeVisible(clearInputBtn);

    if (SerumFinderAudioProcessor::isCapturePlugin)
    {
        recordBtn.setButtonText("Record");
        recordBtn.setTooltip("Record what plays through this track or bus, then press Stop to search with it.");
        recordBtn.onClick = [this] {
            if (liveRecording)
                finishCaptureRecording(true);
            else
                startCaptureRecording();
        };
    }
    else
    {
        recordBtn.setTooltip("Record what your computer is playing (any app, browser, DAW), then press Stop to search "
                             "with it. The arrow on the right picks the output device.");
        recordBtn.onClick = [this] {
            if (recorder != nullptr && recorder->isRecording())
                finishSystemRecording(true);
            else
                startSystemRecordingFromSavedSource();  // starts at once; the arrow picks the device
        };
        recordSourceBtn.setTooltip("Choose what to record: the system output (recommended) or a specific output "
                                   "device. Remembered for next time.");
        recordSourceBtn.onClick = [this] { showRecordSourceMenu(); };
    }
    addChildComponent(recordBtn);  // shown by switchTab() only where hasRecordButton()
    pauseRecordBtn.setTooltip("Pause the recording; Resume continues it in the same take.");
    pauseRecordBtn.onClick = [this] { toggleRecordingPause(); };
    addChildComponent(pauseRecordBtn);  // shown only while recording
    addChildComponent(recordSourceBtn);  // desktop app only, shown by switchTab()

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

    synthFilterBox.addItem("All Synths", 1);
    synthFilterBox.addItem("Serum 1", 2);
    synthFilterBox.addItem("Serum 2", 3);
    synthFilterBox.setSelectedId(juce::jlimit(1, 3, uiState->synthFilterId), juce::dontSendNotification);
    synthFilterBox.onChange = [this] { uiState->synthFilterId = synthFilterBox.getSelectedId(); };
    addAndMakeVisible(synthFilterBox);

    excludeArpsToggle.setToggleState(uiState->excludeArps, juce::dontSendNotification);
    excludeArpsToggle.onClick = [this] {
        uiState->excludeArps = excludeArpsToggle.getToggleState();
        if (uiState->loadedSampleFile.existsAsFile() && uiState->loadedSampleValid && !uiState->isSearching)
            runSearchForFile(uiState->loadedSampleFile);
    };
    addAndMakeVisible(excludeArpsToggle);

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

    queryInfoLabel.setText(uiState->queryInfoText, juce::dontSendNotification);
    queryInfoLabel.setColour(juce::Label::textColourId, colourForTone(uiState->queryInfoTone));
    addAndMakeVisible(queryInfoLabel);

    resultsListBox.setModel(this);
    resultsListBox.setRowHeight(48);
    addAndMakeVisible(resultsListBox);

    // Settings & Indexer Controls
    for (auto* lbl : { &s1PluginLbl, &s2PluginLbl, &libsHeaderLbl })
    {
        lbl->setColour(juce::Label::textColourId, kTextMain);
        addChildComponent(*lbl);
    }
    for (auto* ed : { &s1PluginEdit, &s2PluginEdit })
    {
        addChildComponent(*ed);
    }

#if JUCE_MAC
    s1PluginBrowse.onClick = [this] { browseForFile(s1PluginEdit, "Select Serum 1 Plugin", "*.vst;*.vst3"); };
    s2PluginBrowse.onClick = [this] { browseForFile(s2PluginEdit, "Select Serum2.vst3 Bundle", "*.vst3"); };
#else
    s1PluginBrowse.onClick = [this] { browseForFile(s1PluginEdit, "Select Serum 1 Plugin", "*.dll;*.vst3"); };
    s2PluginBrowse.onClick = [this] { browseForFolder(s2PluginEdit, "Select Serum2.vst3 Bundle"); };
#endif
    addChildComponent(s1PluginBrowse);
    addChildComponent(s2PluginBrowse);

    addLibBtn.onClick = [this] { addExistingFolderInteractive(); };
    createLibBtn.onClick = [this] { createNewFolderInteractive(); };
    detectPathsBtn.onClick = [this] { autoDetectPathsAsync(); };
    saveConfigBtn.onClick = [this] { saveConfigAsync(); };
    startIndexBtn.onClick = [this] { startIndexingAsync(); };
    stopIndexBtn.onClick = [this] { stopIndexingAsync(); };

    for (auto* btn : { &addLibBtn, &createLibBtn, &detectPathsBtn, &saveConfigBtn, &startIndexBtn, &stopIndexBtn })
        addChildComponent(*btn);
    retryFailedToggle.setTooltip("Re-render presets that failed during previous indexing runs.");
    addChildComponent(retryFailedToggle);

    librariesModel = std::make_unique<LibrariesListModel>(*this);
    librariesListBox.setModel(librariesModel.get());
    librariesListBox.setRowHeight(32);
    addChildComponent(librariesListBox);

    addChildComponent(indexProgressBar);
    indexStatsLabel.setColour(juce::Label::textColourId, kTextMuted);
    indexStatsLabel.setText("Index idle.", juce::dontSendNotification);
    addChildComponent(indexStatsLabel);

    indexLogBox.setMultiLine(true);
    indexLogBox.setReadOnly(true);
    indexLogBox.setScrollbarsShown(true);
    addChildComponent(indexLogBox);

    for (auto* b : { &browseAudioBtn, &clearInputBtn, static_cast<juce::TextButton*>(&recordBtn), static_cast<juce::TextButton*>(&pauseRecordBtn), static_cast<juce::TextButton*>(&recordSourceBtn), &addLibBtn, &createLibBtn, &detectPathsBtn, &saveConfigBtn })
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
    switchTab(uiState->activeTab == 1 ? ActiveTab::Settings : ActiveTab::Search);
    updateBackendHealthAsync();
    loadConfigAsync();
    startTimerHz(30);
    // Capture plugin: a recording keeps running while the editor is closed; show it again.
    if (SerumFinderAudioProcessor::isCapturePlugin && audioProcessor.isCaptureRecording())
    {
        setRecordButtonRecording(true);
        beginLiveRecordingView("this track", SerumFinderAudioProcessor::kCapturePeaksPerSecond,
                               SerumFinderAudioProcessor::kCaptureMaxSeconds);
        pauseRecordBtn.setPaused(audioProcessor.isCapturePaused());
        updateRecordingUi();
    }
}

SerumFinderAudioProcessorEditor::~SerumFinderAudioProcessorEditor()
{
    alive->store(false, std::memory_order_release);
    stopTimer();
    liveEditors().removeAllInstancesOf(this);
    resultsListBox.setModel(nullptr);
    librariesListBox.setModel(nullptr);
    setLookAndFeel(nullptr);
}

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
        juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
        aboutOverlay = std::make_unique<sf::AboutOverlay>([] { return gPal; }, [safeThis] {
            if (safeThis != nullptr)
                safeThis->showAbout(false);
        });
        addAndMakeVisible(*aboutOverlay);
    }
    aboutOverlay->setBounds(getLocalBounds());
    aboutOverlay->toFront(true);
    aboutOverlay->grabKeyboardFocus();
}

void SerumFinderAudioProcessorEditor::setDarkTheme(bool dark)
{
    const sf::Palette oldPal = gPal;
    gPal = dark ? sf::makeDarkPalette() : sf::makeLightPalette();
    sf::saveDarkPreference(dark);
    // gPal is shared, so every open Serum Finder window must switch together
    for (auto* ed : liveEditors())
        ed->refreshTheme(oldPal);
}

void SerumFinderAudioProcessorEditor::refreshTheme(const sf::Palette& oldPal)
{
    lookAndFeel.setDark(gPal.dark);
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
    for (auto* l : { &s1PluginLbl, &s2PluginLbl, &libsHeaderLbl })
        l->setColour(juce::Label::textColourId, kTextMain);
    longAudioHintLabel.setColour(juce::Label::textColourId, gPal.accent);
}

bool SerumFinderAudioProcessorEditor::shouldShowLongAudioHint() const
{
    return uiState != nullptr
           && uiState->activeTab == 0
           && uiState->loadedSampleFile.existsAsFile()
           && uiState->loadedSampleValid
           && uiState->loadedSampleDurationSec > kLongAudioHintThresholdSec;
}

int SerumFinderAudioProcessorEditor::getDropZoneHeight() const
{
    return shouldShowLongAudioHint() ? 162 : 142;
}

juce::Rectangle<int> SerumFinderAudioProcessorEditor::getDropZoneTitleBounds() const
{
    return juce::Rectangle<int>(26, 64, juce::jmax(0, getWidth() - 52), 26);
}

void SerumFinderAudioProcessorEditor::onSelectionChanged(bool isFinal)
{
    if (uiState == nullptr)
        return;

    if (isFinal && uiState->loadedSampleDurationSec > 0.0 && uiState->loadedSampleValid)
    {
        // The backend analyzes only the selected fragment, so a moved fragment needs a new search.
        setQueryInfo("Selected "
                         + formatTimeRange(uiState->selectionStartSec, uiState->selectionEndSec, uiState->loadedSampleDurationSec)
                         + " - searching this fragment...",
                     SerumFinderAudioProcessor::UiState::InfoTone::Muted);
        scheduleSelectionSearch();
    }
    else if (!isFinal)
    {
        selectionSearchDueMs = 0;  // still dragging: wait for the mouse to be released
    }
    repaint(getDropZoneTitleBounds());
}

void SerumFinderAudioProcessorEditor::scheduleSelectionSearch()
{
    // Short pause so a few quick clicks on the waveform end in one search, not one per click.
    // A search that is still running finishes first; timerCallback starts this one after it.
    selectionSearchDueMs = juce::jmax<juce::uint32>(1, juce::Time::getMillisecondCounter() + 300);
}

void SerumFinderAudioProcessorEditor::paint(juce::Graphics& g)
{
    g.fillAll(kBgDark);

    // Header bar
    g.setColour(kPanelBg);
    g.fillRect(0, 0, getWidth(), 48);
    g.setColour(gPal.border);
    g.fillRect(0, 48, getWidth(), 1);

    if (backendFailed && statusArrowArea.getWidth() >= 12)
    {
        // "Error (reason) ---->" pointing at the Restart button
        const auto a = statusArrowArea.toFloat();
        const float y = a.getCentreY();
        const float x0 = a.getX() + 2.0f;
        const float x1 = a.getRight() - 3.0f;
        g.setColour(gPal.danger);
        g.drawLine(x0, y, x1 - 1.0f, y, 1.6f);
        juce::Path head;
        head.startNewSubPath(x1 - 5.0f, y - 4.5f);
        head.lineTo(x1, y);
        head.lineTo(x1 - 5.0f, y + 4.5f);
        g.strokePath(head, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    if (uiState != nullptr && uiState->activeTab == 0)
    {
        auto dropZone = juce::Rectangle<float>(14.0f, 58.0f, static_cast<float>(getWidth() - 28),
                                               static_cast<float>(getDropZoneHeight()));
        g.setColour(isDragOver ? kRowSelected : kPanelBg);
        g.fillRoundedRectangle(dropZone, 8.0f);

        const auto& sampleFile = uiState->loadedSampleFile;
        const bool sampleValid = uiState->loadedSampleValid;
        const double sampleDur = uiState->loadedSampleDurationSec;
        const auto& sampleErr = uiState->loadedSampleError;

        juce::Colour borderCol = gPal.border;
        if (isDragOver)
            borderCol = kAccent;
        else if (sampleFile.existsAsFile())
            borderCol = sampleValid ? kAccentGreen : gPal.warning;

        g.setColour(borderCol);
        g.drawRoundedRectangle(dropZone, 8.0f, (isDragOver || sampleFile.existsAsFile()) ? 1.8f : 1.0f);

        auto topInfo = dropZone.reduced(14.0f, 8.0f);
        if (liveRecording)
        {
            auto titleRect = topInfo.removeFromTop(22.0f).toNearestInt();
            titleRect.setLeft(juce::jmax(titleRect.getX(), recordControlsRight() + 10));
            paintLiveRecording(g, titleRect);
        }
        else if (sampleFile.existsAsFile())
        {
            auto titleRect = topInfo.removeFromTop(22.0f).toNearestInt();
            if (hasRecordButton())  // Record (+ source arrow) sits in this corner
                titleRect.setLeft(juce::jmax(titleRect.getX(), recordControlsRight() + 10));
            g.setColour(sampleValid ? kAccentGreen : gPal.warning);
            g.setFont(juce::Font(juce::FontOptions(13.5f, juce::Font::bold)));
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
            g.setFont(juce::Font(juce::FontOptions(14.5f, juce::Font::bold)));
            g.drawText(SerumFinderAudioProcessor::isCapturePlugin
                           ? "Press Record and play your track - or drop a sample here"
                           : "Drop Audio Sample Here (.wav / .mp3 / .flac)",
                       topInfo.withTrimmedBottom(34.0f).toNearestInt(), juce::Justification::centred);
        }
    }
}

void SerumFinderAudioProcessorEditor::layoutHeader()
{
    auto header = getLocalBounds().removeFromTop(48).reduced(12, 8);
    if (brandButton != nullptr)
        brandButton->setBounds(header.removeFromLeft(brandButton->preferredWidth()));
    themeToggle.setBounds(header.removeFromRight(32).withSizeKeepingCentre(30, 30));
    header.removeFromRight(6);
    infoButton.setBounds(header.removeFromRight(32).withSizeKeepingCentre(30, 30));
    header.removeFromRight(8);
    settingsTabBtn.setBounds(header.removeFromRight(145).reduced(2, 0));
    searchTabBtn.setBounds(header.removeFromRight(88).reduced(2, 0));

    const auto oldArrow = statusArrowArea;
    statusArrowArea = {};
    restartBackendBtn.setVisible(backendFailed);
    if (backendFailed)
    {
        restartBackendBtn.setBounds(header.removeFromRight(80).reduced(2, 0));
        // "Error (reason)" hugs its text; the rest of the gap becomes an arrow to the button.
        auto statusArea = header.reduced(6, 0);
        constexpr int minArrow = 22;
        const auto border = statusLabel.getBorderSize();
        const int textW = static_cast<int>(std::ceil(juce::GlyphArrangement::getStringWidth(
                              getLookAndFeel().getLabelFont(statusLabel), statusLabel.getText())))
                          + border.getLeftAndRight() + 2;
        const int labelW = juce::jlimit(0, juce::jmax(0, statusArea.getWidth() - minArrow), textW);
        statusLabel.setBounds(statusArea.removeFromLeft(labelW));
        statusArrowArea = statusArea;
    }
    else
    {
        statusLabel.setBounds(header.reduced(6, 0));
    }
    if (oldArrow != statusArrowArea)
        repaint(0, 0, getWidth(), 48);
}

void SerumFinderAudioProcessorEditor::resized()
{
    if (uiState != nullptr && getWidth() >= 680 && getHeight() >= 480)
    {
        uiState->editorWidth = getWidth();
        uiState->editorHeight = getHeight();
    }

    auto area = getLocalBounds();
    area.removeFromTop(48);
    layoutHeader();
    if (aboutOverlay != nullptr)
        aboutOverlay->setBounds(getLocalBounds());

    auto content = area.reduced(14, 10);

    if (uiState == nullptr || uiState->activeTab == 0)
    {
        auto dropBox = content.removeFromTop(getDropZoneHeight());
        auto inner = dropBox.reduced(14, 8);
        auto titleRow = inner.removeFromTop(22);  // title painted in paint(), after the Record button
        if (hasRecordButton())
        {
            recordBtn.setBounds(titleRow.removeFromLeft(kRecordBtnWidth));
            if (canRecordSystemAudio())
            {
                titleRow.removeFromLeft(2);
                recordSourceBtn.setBounds(titleRow.removeFromLeft(kRecordSourceBtnWidth));
            }
            titleRow.removeFromLeft(8);
            pauseRecordBtn.setBounds(titleRow.removeFromLeft(kPauseBtnWidth));
        }
        auto waveRow = inner.removeFromTop(64);
        liveWaveArea = waveRow;
        auto playCol = waveRow.removeFromLeft(38);
        playCol.removeFromTop(13);
        inputPlayPauseBtn.setBounds(playCol.withSizeKeepingCentre(36, 36));
        waveRow.removeFromLeft(8);
        if (waveformSelector != nullptr)
            waveformSelector->setBounds(waveRow);

        if (shouldShowLongAudioHint())
        {
            inner.removeFromTop(2);
            longAudioHintLabel.setBounds(inner.removeFromTop(18));
        }

        auto dropButtons = dropBox.removeFromBottom(36).reduced(14, 4);
        browseAudioBtn.setBounds(dropButtons.removeFromLeft(140).reduced(2, 0));
        clearInputBtn.setBounds(dropButtons.removeFromLeft(66).reduced(2, 0));
        volumeSlider.setBounds(dropButtons.removeFromRight(165).reduced(2, 0));
        volumeLabel.setBounds(dropButtons.removeFromRight(32));

        content.removeFromTop(8);
        auto filterRow = content.removeFromTop(28);
        synthFilterBox.setBounds(filterRow.removeFromLeft(108));
        filterRow.removeFromLeft(8);
        excludeArpsToggle.setBounds(filterRow.removeFromLeft(90));
        filterRow.removeFromLeft(6);
        topKLabel.setBounds(filterRow.removeFromLeft(44));
        topKSlider.setBounds(filterRow.removeFromLeft(112));
        filterRow.removeFromLeft(8);
        searchNowBtn.setBounds(filterRow.removeFromLeft(84));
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

        auto libsBar = content.removeFromTop(28);
        libsHeaderLbl.setBounds(libsBar.removeFromLeft(112));
        addLibBtn.setBounds(libsBar.removeFromLeft(116).reduced(2, 0));
        createLibBtn.setBounds(libsBar.removeFromLeft(126).reduced(2, 0));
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
    uiState->activeTab = static_cast<int>(tab);
    const bool isSearch = (tab == ActiveTab::Search);

    juce::Component* searchComps[] = {
        &browseAudioBtn, &clearInputBtn, &volumeLabel, &volumeSlider,
        &synthFilterBox, &excludeArpsToggle, &topKLabel, &topKSlider, &searchNowBtn, &queryInfoLabel, &resultsListBox
    };
    for (auto* c : searchComps)
        c->setVisible(isSearch);
    recordBtn.setVisible(isSearch && hasRecordButton());
    pauseRecordBtn.setVisible(isSearch && liveRecording);
    recordSourceBtn.setVisible(isSearch && canRecordSystemAudio());
    inputPlayPauseBtn.setVisible(isSearch && !liveRecording && uiState->loadedSampleFile.existsAsFile());
    if (waveformSelector != nullptr)
        waveformSelector->setVisible(isSearch && !liveRecording && uiState->loadedSampleFile.existsAsFile()
                                     && uiState->loadedSampleDurationSec > 0.0);
    longAudioHintLabel.setVisible(shouldShowLongAudioHint());

    juce::Component* settingsComps[] = {
        &s1PluginLbl, &s1PluginEdit, &s1PluginBrowse,
        &s2PluginLbl, &s2PluginEdit, &s2PluginBrowse,
        &libsHeaderLbl, &addLibBtn, &createLibBtn, &detectPathsBtn, &saveConfigBtn, &librariesListBox,
        &startIndexBtn, &stopIndexBtn, &retryFailedToggle,
        &indexProgressBar, &indexStatsLabel, &indexLogBox
    };
    for (auto* c : settingsComps)
        c->setVisible(!isSearch);

    if (!isSearch)
    {
        if (!configLoaded)
            loadConfigAsync();
        pollIndexStatusAsync();
    }

    searchTabBtn.setToggleState(isSearch, juce::dontSendNotification);
    settingsTabBtn.setToggleState(!isSearch, juce::dontSendNotification);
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
            loadSampleFile(f, true);
            break;
        }
    }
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

void SerumFinderAudioProcessorEditor::listBoxItemDoubleClicked(int row, const juce::MouseEvent&)
{
    playMatchAtRow(row);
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
    if (uiState == nullptr || !uiState->loadedSampleFile.existsAsFile()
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
    if (row < 0 || row >= uiState->matches.size())
        return;
    const auto& m = uiState->matches.getReference(row);
    const bool low = m.recommendedLow && m.previewLowPath.isNotEmpty() && juce::File(m.previewLowPath).existsAsFile();
    if (low || m.previewMidPath.isNotEmpty())
        playMatchRegisterAtRow(row, low);
    else
        togglePlayFile(juce::File(m.previewWavPath), m.presetName + " (" + juce::String(m.scorePct, 1) + "%)");
}

void SerumFinderAudioProcessorEditor::playMatchRegisterAtRow(int row, bool lowRegister)
{
    if (row < 0 || row >= uiState->matches.size())
        return;
    const auto& m = uiState->matches.getReference(row);
    const juce::String& path = lowRegister ? m.previewLowPath : m.previewMidPath;
    if (path.isEmpty())
        return;
    togglePlayFile(juce::File(path),
                   m.presetName + (lowRegister ? " - low C2" : " - high C4") + " (" + juce::String(m.scorePct, 1) + "%)");
}

void SerumFinderAudioProcessorEditor::revealMatchAtRow(int row)
{
    if (row < 0 || row >= uiState->matches.size())
        return;
    auto path = uiState->matches.getReference(row).presetPath;
    juce::Thread::launch([aliveFlag = alive, client = backend, path] {
        if (aliveFlag->load(std::memory_order_acquire))
            client->revealFile(path);
    });
}

void SerumFinderAudioProcessorEditor::dragMatchAtRow(int row)
{
    if (isDraggingOut || row < 0 || row >= uiState->matches.size())
        return;
    auto path = uiState->matches.getReference(row).presetPath;
    auto name = uiState->matches.getReference(row).presetName;
    if (!juce::File(path).existsAsFile())
    {
        setQueryInfo("Preset file missing: " + path, SerumFinderAudioProcessor::UiState::InfoTone::Warning);
        return;
    }

    isDraggingOut = true;
    setQueryInfo("Dragging preset into Serum: " + name, SerumFinderAudioProcessor::UiState::InfoTone::Muted);
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    performExternalDragDropOfFiles({ path }, false, this, [safeThis] {
        if (safeThis != nullptr)
            safeThis->isDraggingOut = false;
    });
}

void SerumFinderAudioProcessorEditor::timerCallback()
{
    tickCounter++;

    if (selectionSearchDueMs != 0 && !uiState->isSearching
        && juce::Time::getMillisecondCounter() >= selectionSearchDueMs)
    {
        selectionSearchDueMs = 0;
        if (uiState->loadedSampleFile.existsAsFile() && uiState->loadedSampleValid)
            runSearchForFile(uiState->loadedSampleFile);
    }

    if (recorder != nullptr)
    {
        if (recorder->hasStoppedByItself() && !recorder->isRecording())
        {
            finishSystemRecording(true);  // max length reached or the device went away
        }
        else if (recorder->isRecording())
        {
            // One peak per tick (30 Hz) for the live waveform; nothing while paused.
            const float peak = recorder->getAndResetPeak();
            if (!recorder->isPaused())
                livePeaks.push_back(peak);
            repaint(liveWaveArea);
            if (tickCounter % 6 == 0)
                updateRecordingUi();
        }
    }
    if (SerumFinderAudioProcessor::isCapturePlugin)
    {
        if (audioProcessor.takeCaptureStoppedByItself())
        {
            finishCaptureRecording(true);  // max length reached (also while the editor was closed)
        }
        else if (liveRecording)
        {
            if (!audioProcessor.isCaptureRecording())
            {
                finishCaptureRecording(true);  // the host changed the sample rate / layout
            }
            else
            {
                audioProcessor.appendCapturePeaks(livePeaks);
                repaint(liveWaveArea);
                if (tickCounter % 6 == 0)
                    updateRecordingUi();
            }
        }
    }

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

    if (isIndexing && (tickCounter % 18 == 0))
        pollIndexStatusAsync();
    // Every 5 s while online; every second otherwise, so the startup timer ticks and a crash
    // is noticed (and auto-restarted) quickly.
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
            int total = static_cast<int>(obj->getProperty("indexed_count"));
            int s1 = static_cast<int>(obj->getProperty("serum1_count"));
            int s2 = static_cast<int>(obj->getProperty("serum2_count"));
            bool indexing = static_cast<bool>(obj->getProperty("indexing"));
            isIndexing = indexing;
            startIndexBtn.setEnabled(!indexing);
            stopIndexBtn.setEnabled(indexing);
            retryFailedToggle.setEnabled(!indexing);
            setStatusInfo("Online  |  Indexed: " + juce::String(total)
                              + " (S1: " + juce::String(s1) + ", S2: " + juce::String(s2) + ")",
                          Tone::Success);
        }
        if (!configLoaded)
            loadConfigAsync();
        if (uiState != nullptr && uiState->activeTab == 1 && !indexStatusLoaded)
            pollIndexStatusAsync();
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
        // The backend is gone, so nothing is being indexed any more.
        isIndexing = false;
        startIndexBtn.setEnabled(true);
        stopIndexBtn.setEnabled(false);
        retryFailedToggle.setEnabled(true);
        setStatusInfo("Error (" + st.reason + ")", Tone::Danger);
        statusLabel.setTooltip(st.detail);
        statusLabel.setMouseCursor(juce::MouseCursor::PointingHandCursor);
    }

    restartBackendBtn.setEnabled(true);
    if (wasFailed != backendFailed || backendFailed)
        layoutHeader();  // the label hugs the error text, so its width follows the message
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
    layoutHeader();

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

    clearInputBtn.setEnabled(hasFile);
    inputPlayPauseBtn.setEnabled(hasFile && uiState->loadedSamplePlayable);
    inputPlayPauseBtn.setVisible(uiState->activeTab == 0 && hasFile && !liveRecording);
    inputPlayPauseBtn.setPlaying(hasFile && isPathCurrentlyPlaying(uiState->loadedSampleFile.getFullPathName()));
    if (waveformSelector != nullptr)
    {
        waveformSelector->setVisible(uiState->activeTab == 0 && hasDuration && !liveRecording);
        waveformSelector->repaint();
    }
    longAudioHintLabel.setVisible(showHint);

    searchNowBtn.setButtonText(uiState->isSearching ? "Searching..." : "Search");
    searchNowBtn.setEnabled(hasFile && uiState->loadedSampleValid && !uiState->isSearching);
    queryInfoLabel.setColour(juce::Label::textColourId, colourForTone(uiState->queryInfoTone));
    queryInfoLabel.setText(uiState->queryInfoText, juce::dontSendNotification);
    resultsListBox.updateContent();
    resultsListBox.repaint();
    if (hintVisibilityChanged)
        resized();
    repaint();
}

void SerumFinderAudioProcessorEditor::clearLoadedSample()
{
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    uiState->searchGeneration++;
    uiState->isSearching = false;
    selectionSearchDueMs = 0;
    uiState->loadedSampleFile = juce::File();
    uiState->loadedSampleDurationSec = 0.0;
    uiState->selectionStartSec = 0.0;
    uiState->selectionEndSec = 0.0;
    uiState->loadedSampleValid = false;
    uiState->loadedSamplePlayable = false;
    uiState->loadedSampleError.clear();
    uiState->loadedWaveformPeaks.clear();
    uiState->matches.clear();
    uiState->queryInfoText = SerumFinderAudioProcessor::defaultQueryInfoText();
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

            const int numBars = 192;
            const juce::int64 totalSamples = reader->lengthInSamples;
            const juce::int64 step = juce::jmax<juce::int64>(1, totalSamples / numBars);
            // Peak over the whole bar span (capped for very long files, so loading stays fast);
            // reading only the start of each span missed most transients and drew a squashed wave.
            const juce::int64 maxPerBar = 16384;
            const int chunkSize = static_cast<int>(juce::jmin<juce::int64>(step, 4096));
            juce::AudioBuffer<float> tmpBuf(1, chunkSize);
            uiState->loadedWaveformPeaks.reserve(numBars);
            for (int b = 0; b < numBars; ++b)
            {
                const juce::int64 startSample = static_cast<juce::int64>(b) * step;
                if (startSample >= totalSamples)
                    break;
                const juce::int64 barLen = juce::jmin(juce::jmin(step, maxPerBar), totalSamples - startSample);
                float pk = 0.0f;
                for (juce::int64 off = 0; off < barLen; off += chunkSize)
                {
                    const int toRead = static_cast<int>(juce::jmin<juce::int64>(chunkSize, barLen - off));
                    reader->read(&tmpBuf, 0, toRead, startSample + off, true, false);
                    pk = juce::jmax(pk, tmpBuf.getMagnitude(0, 0, toRead));
                }
                // Same scale as the live recording view (square root of the peak), so a take does
                // not shrink when recording stops and quiet material stays visible.
                uiState->loadedWaveformPeaks.push_back(juce::jlimit(0.0f, 1.0f, std::sqrt(pk)));
            }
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

void SerumFinderAudioProcessorEditor::loadSampleFile(const juce::File& file, bool autoSearch)
{
    if (!file.existsAsFile())
        return;

    if (recorder != nullptr && recorder->isRecording())
        finishSystemRecording(false);  // a dropped / browsed file replaces the recording in progress
    if (SerumFinderAudioProcessor::isCapturePlugin && liveRecording)
        finishCaptureRecording(false);
    selectionSearchDueMs = 0;
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    analyzeLoadedSampleFile(file, true);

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
        return;
    }

    syncSearchControlsFromState();
    if (autoSearch)
        runSearchForFile(file);
}

void SerumFinderAudioProcessorEditor::runSearchForFile(const juce::File& file)
{
    if (uiState->isSearching || !file.existsAsFile())
        return;
    selectionSearchDueMs = 0;  // this search already uses the current fragment

    if (uiState->loadedSampleFile != file)
    {
        loadSampleFile(file, false);
        if (!uiState->loadedSampleValid)
            return;
    }

    const int topK = juce::roundToInt(topKSlider.getValue());
    const int filterId = synthFilterBox.getSelectedId();
    const juce::String synthFilter = (filterId == 2) ? "serum1" : (filterId == 3 ? "serum2" : "all");
    const bool excludeArps = excludeArpsToggle.getToggleState();

    const double sampleDur = uiState->loadedSampleDurationSec;
    const double startSec = (sampleDur > 0.0 && uiState->selectionEndSec > uiState->selectionStartSec)
                                ? uiState->selectionStartSec
                                : -1.0;
    const double endSec = (sampleDur > 0.0 && uiState->selectionEndSec > uiState->selectionStartSec)
                              ? uiState->selectionEndSec
                              : -1.0;
    const juce::String rangeLabel = (endSec > startSec)
                                        ? (" [" + formatTimeRange(startSec, endSec, sampleDur) + "]")
                                        : "";

    uiState->synthFilterId = filterId;
    uiState->excludeArps = excludeArps;
    uiState->topK = topK;
    uiState->isSearching = true;
    const juce::uint64 gen = ++uiState->searchGeneration;
    setQueryInfo("Analyzing timbre & searching: " + file.getFileName() + rangeLabel + "...",
                 SerumFinderAudioProcessor::UiState::InfoTone::Muted);
    syncSearchControlsFromState();

    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, state = uiState, client = backend, file, topK, synthFilter, excludeArps, startSec, endSec, rangeLabel, gen] {
        // Keep running even if the DAW closes/hides the editor while the user opens Serum.
        client->ensureBackendStarted();
        juce::Array<SearchMatch> results;
        int indexedTotal = 0;
        juce::String err;
        bool ok = client->searchAudioFile(file, topK, synthFilter, excludeArps, startSec, endSec, results, indexedTotal, err);

        juce::MessageManager::callAsync([safeThis, state, ok, results, indexedTotal, err, file, rangeLabel, gen] {
            if (state->searchGeneration != gen)
                return;
            state->isSearching = false;
            using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
            if (!ok)
            {
                state->queryInfoText = "Search error: " + err;
                state->queryInfoTone = Tone::Danger;
            }
            else
            {
                state->matches = results;
                state->queryInfoTone = Tone::Muted;
                if (results.isEmpty())
                    state->queryInfoText = "No matches (indexed presets: " + juce::String(indexedTotal)
                                           + "). Index libraries in the second tab first.";
                else
                    state->queryInfoText = "Top " + juce::String(results.size())
                                           + " timbre matches for " + file.getFileName() + rangeLabel
                                           + " (drag :: Drag into Serum)";
            }
            if (safeThis != nullptr)
                safeThis->syncSearchControlsFromState();
        });
    });
}

namespace
{
constexpr double kMaxRecordSec = 60.0;
constexpr int kKeepRecordings = 30;  // older "Recording *.wav" files in the Recordings folder are removed

juce::String formatClock(double sec)
{
    const int s = juce::jmax(0, static_cast<int>(sec));
    return juce::String(s / 60) + ":" + juce::String(s % 60).paddedLeft('0', 2);
}

// Desktop app: the output device to record from, chosen with the arrow next to Record and kept
// in ui.json. Empty id = the Windows default output (the default until the user picks one).
juce::String loadUiString(const char* key)
{
    auto v = juce::JSON::parse(sf::uiSettingsFile());
    if (auto* obj = v.getDynamicObject())
        return obj->getProperty(key).toString();
    return {};
}

void saveUiStrings(const juce::StringPairArray& values)
{
    auto f = sf::uiSettingsFile();
    f.getParentDirectory().createDirectory();
    auto v = juce::JSON::parse(f);
    auto* obj = v.getDynamicObject();
    if (obj == nullptr)
        v = juce::var(obj = new juce::DynamicObject());
    for (const auto& k : values.getAllKeys())
        obj->setProperty(k, values[k]);
    f.replaceWithText(juce::JSON::toString(v, false));
}
} // namespace

bool SerumFinderAudioProcessorEditor::canRecordSystemAudio() const
{
    // Desktop app only. Inside a DAW, "Serum Finder Capture" (an effect on a track or the master)
    // records what plays through the mixer instead.
    return audioProcessor.wrapperType == juce::AudioProcessor::wrapperType_Standalone
           && sf::SystemAudioRecorder::isSupported();
}

bool SerumFinderAudioProcessorEditor::hasRecordButton() const
{
    return SerumFinderAudioProcessor::isCapturePlugin || canRecordSystemAudio();
}

int SerumFinderAudioProcessorEditor::recordControlsRight() const
{
    if (liveRecording)
        return pauseRecordBtn.getRight();
    return canRecordSystemAudio() ? recordSourceBtn.getRight() : recordBtn.getRight();
}

void SerumFinderAudioProcessorEditor::showRecordSourceMenu()
{
    const auto devices = sf::SystemAudioRecorder::listOutputDevices();
    const auto savedId = loadUiString("record_device_id");
    bool savedFound = false;
    juce::String defaultName;
    for (const auto& d : devices)
    {
        if (d.isDefault)
            defaultName = juce::String(d.name.c_str());
        savedFound = savedFound || (savedId.isNotEmpty() && juce::String(d.id.c_str()) == savedId);
    }

    juce::PopupMenu menu;
    menu.addSectionHeader("Record what plays through:");
    menu.addItem(1, "System output (recommended)" + (defaultName.isNotEmpty() ? (" - " + defaultName) : juce::String()),
                 true, !savedFound);
    if (!devices.empty())
    {
        menu.addSeparator();
        for (size_t i = 0; i < devices.size(); ++i)
            menu.addItem(static_cast<int>(i) + 2,
                         juce::String(devices[i].name.c_str()) + (devices[i].isDefault ? "  (default)" : ""), true,
                         savedFound && juce::String(devices[i].id.c_str()) == savedId);
    }
    else
    {
        menu.addItem(100000, "No output devices found", false);
    }

    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&recordSourceBtn),
                       [safeThis, devices](int result) {
                           if (safeThis == nullptr || result <= 0)
                               return;
                           juce::StringPairArray values;
                           juce::String name;
                           if (result == 1)
                           {
                               values.set("record_device_id", {});
                               values.set("record_device_name", {});
                               name = "the system output";
                           }
                           else
                           {
                               const auto idx = static_cast<size_t>(result - 2);
                               if (idx >= devices.size())
                                   return;
                               name = juce::String(devices[idx].name.c_str());
                               values.set("record_device_id", juce::String(devices[idx].id.c_str()));
                               values.set("record_device_name", name);
                           }
                           saveUiStrings(values);
                           safeThis->setQueryInfo("Record now captures " + name + ". Press Record to start.",
                                                  SerumFinderAudioProcessor::UiState::InfoTone::Muted);
                       });
}

void SerumFinderAudioProcessorEditor::startSystemRecordingFromSavedSource()
{
    // The device picked with the arrow, if it is still there; otherwise the Windows default output.
    const auto devices = sf::SystemAudioRecorder::listOutputDevices();
    const auto savedId = loadUiString("record_device_id");
    juce::String defaultName;
    for (const auto& d : devices)
    {
        if (savedId.isNotEmpty() && juce::String(d.id.c_str()) == savedId)
        {
            startSystemRecording(d.id, juce::String(d.name.c_str()));
            return;
        }
        if (d.isDefault)
            defaultName = juce::String(d.name.c_str());
    }
    startSystemRecording({}, defaultName.isNotEmpty() ? defaultName : juce::String("the system output"));
}

void SerumFinderAudioProcessorEditor::startSystemRecording(const std::wstring& deviceId, const juce::String& deviceName)
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    if (recorder != nullptr && recorder->isRecording())
        return;

    // Our own preview would end up in the recording.
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    updatePlaybackIcons();

    recorder = std::make_unique<sf::SystemAudioRecorder>();
    std::string err;
    if (!recorder->start(deviceId, kMaxRecordSec, err))
    {
        recorder.reset();
        setQueryInfo("Could not record from " + deviceName + ": " + juce::String(err)
                         + ". Pick another device with the arrow next to Record.",
                     Tone::Warning);
        return;
    }

    recordingDeviceName = deviceName;
    setRecordButtonRecording(true);
    beginLiveRecordingView(deviceName, 30.0, kMaxRecordSec);  // one peak per 30 Hz timer tick
    updateRecordingUi();
}

void SerumFinderAudioProcessorEditor::setRecordButtonRecording(bool isRecording)
{
    recordBtn.getProperties().set(sf::kRole, isRecording ? sf::kDanger : sf::kGhost);
    recordBtn.setRecording(isRecording);
    if (isRecording)
    {
        recordBtn.setTooltip("Stop recording and search with what was recorded.");
    }
    else if (SerumFinderAudioProcessor::isCapturePlugin)
    {
        recordBtn.setButtonText("Record");
        recordBtn.setTooltip("Record what plays through this track or bus, then press Stop to search with it.");
    }
    else
    {
        recordBtn.setButtonText("Record PC Audio");
        recordBtn.setTooltip("Record what your computer is playing (any app, browser, DAW), then press Stop to search "
                             "with it. The arrow on the right picks the output device.");
    }
    recordBtn.repaint();
    recordSourceBtn.setEnabled(!isRecording);
    pauseRecordBtn.setPaused(false);
    pauseRecordBtn.setVisible(isRecording && uiState->activeTab == 0);
}

bool SerumFinderAudioProcessorEditor::isRecordingPaused() const
{
    if (SerumFinderAudioProcessor::isCapturePlugin)
        return audioProcessor.isCapturePaused();
    return recorder != nullptr && recorder->isPaused();
}

void SerumFinderAudioProcessorEditor::toggleRecordingPause()
{
    if (!liveRecording)
        return;
    const bool pause = !isRecordingPaused();
    if (SerumFinderAudioProcessor::isCapturePlugin)
        audioProcessor.setCapturePaused(pause);
    else if (recorder != nullptr)
        recorder->setPaused(pause);
    pauseRecordBtn.setPaused(pause);
    updateRecordingUi();
    repaint(liveWaveArea.getUnion(getDropZoneTitleBounds()));
}

void SerumFinderAudioProcessorEditor::beginLiveRecordingView(const juce::String& sourceName, double peaksPerSecond,
                                                             double maxSeconds)
{
    liveRecording = true;
    recordingDeviceName = sourceName;
    livePeaks.clear();
    livePeaks.reserve(static_cast<size_t>(peaksPerSecond * maxSeconds) + 16);
    livePeaksPerSec = peaksPerSecond;
    liveMaxSec = maxSeconds;
    // The recorded waveform replaces the loaded sample's view until Stop.
    inputPlayPauseBtn.setVisible(false);
    if (waveformSelector != nullptr)
        waveformSelector->setVisible(false);
    longAudioHintLabel.setVisible(false);
    repaint();
}

void SerumFinderAudioProcessorEditor::endLiveRecordingView()
{
    if (!liveRecording)
        return;
    liveRecording = false;
    livePeaks.clear();
    syncSearchControlsFromState();  // brings back the sample's waveform and play button
    repaint();
}

float SerumFinderAudioProcessorEditor::recentLivePeak() const
{
    // Loudest of the last ~0.3 s
    const size_t n = livePeaks.size();
    const size_t window = static_cast<size_t>(juce::jmax(1.0, livePeaksPerSec * 0.3));
    float peak = 0.0f;
    for (size_t i = (n > window ? n - window : 0); i < n; ++i)
        peak = juce::jmax(peak, livePeaks[i]);
    return peak;
}

double SerumFinderAudioProcessorEditor::liveRecordedSeconds() const
{
    if (SerumFinderAudioProcessor::isCapturePlugin)
        return audioProcessor.getCaptureRecordedSeconds();
    return recorder != nullptr ? recorder->getRecordedSeconds() : 0.0;
}

void SerumFinderAudioProcessorEditor::paintLiveRecording(juce::Graphics& g, juce::Rectangle<int> titleRect)
{
    const bool paused = isRecordingPaused();
    const double secs = liveRecordedSeconds();
    g.setFont(juce::Font(juce::FontOptions(13.5f, juce::Font::bold)));
    g.setColour(paused ? gPal.warning : gPal.danger);
    g.drawText((paused ? "Paused  " : "Recording  ") + formatClock(secs) + " / " + formatClock(liveMaxSec)
                   + "  |  " + recordingDeviceName,
               titleRect, juce::Justification::centredLeft, true);

    if (liveWaveArea.isEmpty())
        return;
    const auto area = liveWaveArea.toFloat();
    g.setColour(kRowBg);
    g.fillRoundedRectangle(area, 6.0f);
    const float cy = area.getCentreY();
    const float halfH = area.getHeight() * 0.5f - 4.0f;
    g.setColour(gPal.border);
    g.fillRect(area.getX() + 4.0f, cy - 0.5f, area.getWidth() - 8.0f, 1.0f);

    // The whole take so far, fitted to the width; the time axis starts at 10 s and grows.
    const int n = static_cast<int>(livePeaks.size());
    const double perSec = juce::jmax(1.0, livePeaksPerSec);
    const double span = juce::jmax(10.0, n / perSec);
    const int cols = juce::jmax(1, static_cast<int>(area.getWidth()) - 8);
    const float x0 = area.getX() + 4.0f;
    bool anySound = false;
    g.setColour(paused ? gPal.warning : gPal.danger);
    float lastX = x0;
    for (int x = 0; x < cols; ++x)
    {
        const int i0 = static_cast<int>(x * span * perSec / cols);
        if (i0 >= n)
            break;
        const int i1 = juce::jlimit(i0 + 1, n, static_cast<int>((x + 1) * span * perSec / cols));
        float m = 0.0f;
        for (int i = i0; i < i1; ++i)
            m = juce::jmax(m, livePeaks[static_cast<size_t>(i)]);
        anySound = anySound || m > 0.001f;
        // Square root of the peak: loud parts keep their shape, and a quiet source (-40 dB = 10 %)
        // still shows up instead of a flat line
        const float norm = juce::jlimit(0.0f, 1.0f, std::sqrt(m));
        const float h = juce::jmax(0.5f, norm * halfH);
        g.fillRect(x0 + static_cast<float>(x), cy - h, 1.0f, h * 2.0f);
        lastX = x0 + static_cast<float>(x) + 1.0f;
    }
    g.setColour(gPal.text.withAlpha(0.5f));  // where the recording is now
    g.fillRect(lastX, area.getY() + 3.0f, 1.0f, area.getHeight() - 6.0f);

    if (!anySound && n / perSec >= 1.0)
    {
        g.setColour(gPal.warning);
        g.setFont(juce::Font(juce::FontOptions(12.5f)));
        g.drawText(SerumFinderAudioProcessor::isCapturePlugin
                       ? "No signal: start playback, or put Serum Finder Capture on the track you hear"
                       : "No signal: play something, or pick the device you hear it on (arrow next to Record)",
                   area.reduced(10.0f, 0.0f).toNearestInt(), juce::Justification::centred, true);
    }
}

void SerumFinderAudioProcessorEditor::updateRecordingUi()
{
    if (!liveRecording)
        return;
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    const double secs = liveRecordedSeconds();
    const float peak = recentLivePeak();
    recordBtn.setButtonText("Stop  " + formatClock(secs));
    recordBtn.repaint();
    repaint(getDropZoneTitleBounds());

    if (isRecordingPaused())
    {
        setQueryInfo("Paused at " + formatClock(secs) + ". Resume to continue the same take, or Stop to search.",
                     Tone::Warning);
        return;
    }
    const juce::String level = peak < 0.001f
                                   ? juce::String("no sound yet")
                                   : ("level " + juce::String(juce::Decibels::gainToDecibels(peak), 0) + " dB");
    setQueryInfo("REC " + formatClock(secs) + " / " + formatClock(liveMaxSec) + " from " + recordingDeviceName
                     + " (" + level + "). Play your sound, then press Stop.",
                 peak < 0.001f ? Tone::Warning : Tone::Danger);
}

void SerumFinderAudioProcessorEditor::finishSystemRecording(bool keepAudio)
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    if (recorder == nullptr)
        return;

    recorder->stop();
    const juce::String asyncError(recorder->getAsyncError());
    const auto samples = recorder->takeSamples();
    const int rate = recorder->getSampleRate();
    const int numCh = recorder->getNumChannels();
    recorder.reset();

    setRecordButtonRecording(false);
    endLiveRecordingView();

    if (!keepAudio)
        return;

    const int frames = (rate > 0 && numCh > 0) ? static_cast<int>(samples.size() / static_cast<size_t>(numCh)) : 0;
    if (frames == 0)
    {
        setQueryInfo(asyncError.isNotEmpty() ? asyncError : juce::String("Nothing was recorded."), Tone::Warning);
        return;
    }

    juce::AudioBuffer<float> audio(numCh, frames);
    for (int c = 0; c < numCh; ++c)
    {
        auto* dst = audio.getWritePointer(c);
        for (int f = 0; f < frames; ++f)
            dst[f] = samples[static_cast<size_t>(f) * static_cast<size_t>(numCh) + static_cast<size_t>(c)];
    }

    const bool loaded = storeAndSearchRecording(
        audio, static_cast<double>(rate),
        "The recording is silent: nothing played through " + recordingDeviceName
            + ". Pick the device you hear the sound on with the arrow next to Record (apps using ASIO or exclusive "
              "mode bypass Windows and cannot be recorded).");
    if (loaded && asyncError.isNotEmpty() && !uiState->isSearching)
        setQueryInfo(asyncError, Tone::Warning);
}

void SerumFinderAudioProcessorEditor::startCaptureRecording()
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    if (liveRecording)
        return;
    // The preview is mixed in after the recording point, but stop it anyway: it is distracting.
    audioProcessor.stopPreview(true);
    uiState->currentlyPlayingPath.clear();
    updatePlaybackIcons();

    if (!audioProcessor.startCaptureRecording())
    {
        setQueryInfo("Your DAW has not started audio for Serum Finder Capture yet. Turn the track on or start "
                     "playback once, then press Record again.",
                     Tone::Warning);
        return;
    }
    setRecordButtonRecording(true);
    beginLiveRecordingView("this track", SerumFinderAudioProcessor::kCapturePeaksPerSecond,
                           SerumFinderAudioProcessor::kCaptureMaxSeconds);
    updateRecordingUi();
}

void SerumFinderAudioProcessorEditor::finishCaptureRecording(bool keepAudio)
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    audioProcessor.stopCaptureRecording();
    audioProcessor.takeCaptureStoppedByItself();
    setRecordButtonRecording(false);
    endLiveRecordingView();
    if (!keepAudio)
        return;

    juce::AudioBuffer<float> audio;
    double rate = 0.0;
    if (!audioProcessor.copyCapturedAudio(audio, rate) || audio.getNumSamples() == 0 || rate <= 0.0)
    {
        setQueryInfo("Nothing was recorded: no audio reached Serum Finder Capture. Start playback in your DAW "
                     "while recording.",
                     Tone::Warning);
        return;
    }
    storeAndSearchRecording(audio, rate,
                            "The recording is silent: nothing played through this track while recording. "
                            "Start playback (or put Serum Finder Capture on the track you hear) and record again.");
}

bool SerumFinderAudioProcessorEditor::storeAndSearchRecording(const juce::AudioBuffer<float>& audio, double sampleRate,
                                                              const juce::String& silentMessage)
{
    using Tone = SerumFinderAudioProcessor::UiState::InfoTone;
    const int numCh = audio.getNumChannels();
    const int frames = audio.getNumSamples();
    const int rate = juce::roundToInt(sampleRate);
    if (numCh <= 0 || frames <= 0 || rate <= 0)
    {
        setQueryInfo(silentMessage, Tone::Warning);
        return false;
    }

    // Trim the silence before and after the sound, so the default 2 s fragment starts on it.
    constexpr float kSilence = 0.001f;  // about -60 dBFS
    int first = -1;
    int last = -1;
    for (int f = 0; f < frames; ++f)
    {
        for (int c = 0; c < numCh; ++c)
        {
            if (std::abs(audio.getSample(c, f)) > kSilence)
            {
                if (first < 0)
                    first = f;
                last = f;
                break;
            }
        }
    }
    if (first < 0)
    {
        setQueryInfo(silentMessage, Tone::Warning);
        return false;
    }
    const int startFrame = juce::jmax(0, first - static_cast<int>(0.02 * rate));
    const int endFrame = juce::jmin(frames, last + 1 + static_cast<int>(0.15 * rate));
    const int numFrames = endFrame - startFrame;

    auto dir = BackendClient::getAppDataDir().getChildFile("Recordings");
    dir.createDirectory();
    auto file = dir.getChildFile("Recording " + juce::Time::getCurrentTime().formatted("%Y-%m-%d %H-%M-%S") + ".wav")
                    .getNonexistentSibling();

    bool written = false;
    {
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::FileOutputStream> out(file.createOutputStream());
        if (out != nullptr && out->openedOk())
        {
            std::unique_ptr<juce::AudioFormatWriter> writer(
                wav.createWriterFor(out.get(), static_cast<double>(rate), static_cast<unsigned int>(numCh), 24, {}, 0));
            if (writer != nullptr)
            {
                out.release();  // owned by the writer now
                written = writer->writeFromAudioSampleBuffer(audio, startFrame, numFrames);
            }
        }
    }
    if (!written)
    {
        file.deleteFile();
        setQueryInfo("Could not save the recording to " + dir.getFullPathName(), Tone::Danger);
        return false;
    }

    // Keep the folder small: only the newest recordings stay.
    auto old = dir.findChildFiles(juce::File::findFiles, false, "Recording *.wav");
    if (old.size() > kKeepRecordings)
    {
        std::sort(old.begin(), old.end(), [](const juce::File& a, const juce::File& b) {
            return a.getLastModificationTime() > b.getLastModificationTime();
        });
        for (int i = kKeepRecordings; i < old.size(); ++i)
            if (old[i] != file)
                old[i].deleteFile();
    }

    loadSampleFile(file, true);
    return true;
}

void SerumFinderAudioProcessorEditor::populateLocalDefaults()
{
#if JUCE_MAC
    const juce::File sysPlugs("/Library/Audio/Plug-Ins");
    const juce::File usrPlugs = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                                    .getChildFile("Library/Audio/Plug-Ins");

    if (s1PluginEdit.isEmpty())
    {
        const juce::Array<juce::File> s1Candidates {
            sysPlugs.getChildFile("VST/Serum.vst"),
            sysPlugs.getChildFile("VST3/Serum.vst3"),
            sysPlugs.getChildFile("VST3/Xfer/Serum.vst3"),
            usrPlugs.getChildFile("VST/Serum.vst"),
            usrPlugs.getChildFile("VST3/Serum.vst3"),
            usrPlugs.getChildFile("VST3/Xfer/Serum.vst3")
        };
        for (const auto& c : s1Candidates)
        {
            if (c.exists())
            {
                s1PluginEdit.setText(c.getFullPathName(), false);
                break;
            }
        }
    }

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

    auto checkMacLib = [&](const juce::String& name, const juce::String& synth, const juce::String& sub) {
        const juce::Array<juce::File> dirs {
            sysPresets.getChildFile(sub).getChildFile("Presets"),
            usrPresets.getChildFile(sub).getChildFile("Presets"),
            docs.getChildFile("Xfer").getChildFile(sub).getChildFile("Presets")
        };
        for (const auto& d : dirs)
        {
            if (d.isDirectory())
            {
                addOrUpdateLibrary(name, synth, d.getFullPathName(), true);
                return;
            }
        }
    };

    checkMacLib("Serum 1 Presets", "serum1", "Serum Presets");
    checkMacLib("Serum 2 Presets", "serum2", "Serum 2 Presets");
#else
    auto progFiles = juce::File::getSpecialLocation(juce::File::globalApplicationsDirectory);
    auto commonVst3 = progFiles.getChildFile("Common Files").getChildFile("VST3");

    if (s1PluginEdit.isEmpty())
    {
        juce::Array<juce::File> s1Candidates {
            progFiles.getChildFile("VstPlugins").getChildFile("Xfer").getChildFile("Serum_x64.dll"),
            progFiles.getChildFile("VstPlugins").getChildFile("Serum_x64.dll"),
            progFiles.getChildFile("Steinberg").getChildFile("VstPlugins").getChildFile("Xfer").getChildFile("Serum_x64.dll"),
            commonVst3.getChildFile("Xfer").getChildFile("Serum.vst3"),
            commonVst3.getChildFile("Serum.vst3")
        };
        for (const auto& c : s1Candidates)
        {
            if (c.exists())
            {
                s1PluginEdit.setText(c.getFullPathName(), false);
                break;
            }
        }
    }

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

    auto checkDocsLib = [&](const juce::String& name, const juce::String& synth, const juce::String& sub) {
        auto d1 = docs.getChildFile("Xfer").getChildFile(sub).getChildFile("Presets");
        if (d1.isDirectory())
        {
            addOrUpdateLibrary(name, synth, d1.getFullPathName(), true);
            return;
        }
        auto d2 = oneDriveDocs.getChildFile("Xfer").getChildFile(sub).getChildFile("Presets");
        if (d2.isDirectory())
            addOrUpdateLibrary(name, synth, d2.getFullPathName(), true);
    };

    checkDocsLib("Serum 1 Presets", "serum1", "Serum Presets");
    checkDocsLib("Serum 2 Presets", "serum2", "Serum 2 Presets");
#endif
}

void SerumFinderAudioProcessorEditor::addOrUpdateLibrary(
    const juce::String& name, const juce::String& synth, const juce::String& path, bool enabled)
{
    auto cleanPath = path.trim();
    if (cleanPath.isEmpty())
        return;

    for (auto& existing : libraries)
    {
        if (existing.path.equalsIgnoreCase(cleanPath))
            return;
    }

    LibraryEntry entry;
    entry.name = name.trim().isNotEmpty() ? name.trim() : juce::File(cleanPath).getFileName();
    entry.synth = (synth == "serum2") ? "serum2" : "serum1";
    entry.path = cleanPath;
    entry.enabled = enabled;
    libraries.add(entry);
    librariesListBox.updateContent();
    librariesListBox.repaint();
}

void SerumFinderAudioProcessorEditor::addExistingFolderInteractive()
{
    auto startDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("Xfer");
    if (!startDir.isDirectory())
        startDir = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);

    fileChooser = std::make_unique<juce::FileChooser>("Add Existing Preset Folder", startDir, "*");
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    fileChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                             [safeThis](const juce::FileChooser& fc) {
                                 if (safeThis == nullptr)
                                     return;
                                 auto folder = fc.getResult();
                                 if (!folder.isDirectory())
                                     return;

                                 const bool hasSerum2Files = !folder.findChildFiles(juce::File::findFiles, true, "*.SerumPreset").isEmpty();
                                 const juce::String synth = (hasSerum2Files || folder.getFullPathName().containsIgnoreCase("Serum 2"))
                                                                ? "serum2"
                                                                : "serum1";
                                 safeThis->addOrUpdateLibrary(folder.getFileName(), synth, folder.getFullPathName(), true);
                                 safeThis->saveConfigAsync();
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
                                 aw->addComboBox("synthType", { "Serum 1 (.fxp)", "Serum 2 (.SerumPreset)" }, "Synth:");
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
                                         const int synthIdx = safeAw->getComboBoxComponent("synthType")->getSelectedItemIndex();
                                         const juce::String synth = (synthIdx == 1) ? "serum2" : "serum1";
                                         safeThis->addOrUpdateLibrary(name, synth, newDir.getFullPathName(), true);
                                         safeThis->saveConfigAsync();
                                     }),
                                     true);
                             });
}

void SerumFinderAudioProcessorEditor::toggleLibraryEnabled(int row, bool enabled)
{
    if (row >= 0 && row < libraries.size())
    {
        libraries.getReference(row).enabled = enabled;
        librariesListBox.repaintRow(row);
    }
}

void SerumFinderAudioProcessorEditor::toggleLibrarySynth(int row)
{
    if (row >= 0 && row < libraries.size())
    {
        auto& item = libraries.getReference(row);
        item.synth = (item.synth == "serum2") ? "serum1" : "serum2";
        librariesListBox.updateContent();
        librariesListBox.repaint();
    }
}

void SerumFinderAudioProcessorEditor::removeLibraryAtRow(int row)
{
    if (row >= 0 && row < libraries.size())
    {
        libraries.remove(row);
        librariesListBox.updateContent();
        librariesListBox.repaint();
    }
}

void SerumFinderAudioProcessorEditor::loadConfigAsync()
{
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, aliveFlag = alive, client = backend] {
        if (!aliveFlag->load(std::memory_order_acquire))
            return;
        juce::var cfg;
        if (!client->getConfig(cfg))
            return;

        juce::MessageManager::callAsync([safeThis, cfg] {
            if (safeThis == nullptr)
                return;
            safeThis->configLoaded = true;
            if (auto* obj = cfg.getDynamicObject())
            {
                auto s1p = obj->getProperty("serum1_plugin_path").toString();
                auto s2p = obj->getProperty("serum2_plugin_path").toString();
                if (s1p.isNotEmpty())
                    safeThis->s1PluginEdit.setText(s1p, false);
                if (s2p.isNotEmpty())
                    safeThis->s2PluginEdit.setText(s2p, false);

                if (auto* libs = obj->getProperty("preset_libraries").getArray())
                {
                    // Respect the saved list from config.json (do not re-add deleted defaults).
                    safeThis->libraries.clear();
                    for (const auto& item : *libs)
                    {
                        if (auto* lib = item.getDynamicObject())
                        {
                            safeThis->addOrUpdateLibrary(
                                lib->getProperty("name").toString(),
                                lib->getProperty("synth").toString(),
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
                            safeThis->addOrUpdateLibrary(
                                lib->getProperty("name").toString(),
                                lib->getProperty("synth").toString(),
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

void SerumFinderAudioProcessorEditor::saveConfigAsync()
{
    auto* root = new juce::DynamicObject();
    root->setProperty("serum1_plugin_path", s1PluginEdit.getText().trim());
    root->setProperty("serum2_plugin_path", s2PluginEdit.getText().trim());

    juce::Array<juce::var> libs;
    for (const auto& entry : libraries)
    {
        if (entry.path.trim().isEmpty())
            continue;
        auto* l = new juce::DynamicObject();
        l->setProperty("name", entry.name);
        l->setProperty("synth", entry.synth);
        l->setProperty("path", entry.path.trim());
        l->setProperty("enabled", entry.enabled);
        libs.add(juce::var(l));
    }
    root->setProperty("preset_libraries", libs);

    juce::var payload(root);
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
            safeThis->indexStatsLabel.setText(ok ? "Saved config.json." : ("Save failed: " + err),
                                              juce::dontSendNotification);
        });
    });
}

void SerumFinderAudioProcessorEditor::startIndexingAsync()
{
    if (isIndexing)
        return;

    auto* root = new juce::DynamicObject();
    root->setProperty("serum1_plugin_path", s1PluginEdit.getText().trim());
    root->setProperty("serum2_plugin_path", s2PluginEdit.getText().trim());

    juce::Array<juce::var> libs;
    for (const auto& entry : libraries)
    {
        if (entry.path.trim().isEmpty())
            continue;
        auto* l = new juce::DynamicObject();
        l->setProperty("name", entry.name);
        l->setProperty("synth", entry.synth);
        l->setProperty("path", entry.path.trim());
        l->setProperty("enabled", entry.enabled);
        libs.add(juce::var(l));
    }
    root->setProperty("preset_libraries", libs);
    juce::var payload(root);

    const bool retryFailed = retryFailedToggle.getToggleState();

    isIndexing = true;
    startIndexBtn.setEnabled(false);
    stopIndexBtn.setEnabled(true);
    retryFailedToggle.setEnabled(false);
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
            if (!ok)
            {
                safeThis->isIndexing = false;
                safeThis->startIndexBtn.setEnabled(true);
                safeThis->stopIndexBtn.setEnabled(false);
                safeThis->retryFailedToggle.setEnabled(true);
                safeThis->indexStatsLabel.setText("Could not start indexing: " + err, juce::dontSendNotification);
                return;
            }
            safeThis->pollIndexStatusAsync();
        });
    });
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
    if (pollBusy->exchange(true))
        return;
    juce::Component::SafePointer<SerumFinderAudioProcessorEditor> safeThis(this);
    juce::Thread::launch([safeThis, client = backend, busy = pollBusy] {
        juce::var status;
        const bool ok = client->getIndexStatus(status);
        busy->store(false);
        if (!ok)
            return;

        juce::MessageManager::callAsync([safeThis, status] {
            if (safeThis == nullptr)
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

                safeThis->isIndexing = running;
                safeThis->startIndexBtn.setEnabled(!running);
                safeThis->stopIndexBtn.setEnabled(running);
                safeThis->retryFailedToggle.setEnabled(!running);
                safeThis->indexProgressValue = total > 0
                    ? juce::jlimit(0.0, 1.0, static_cast<double>(indexed + failed) / static_cast<double>(total))
                    : 0.0;

                if (running)
                {
                    // time left first: the preset name at the end may get cut off
                    safeThis->indexStatsLabel.setText(
                        "Indexing: " + formatIndexEta(obj->getProperty("eta_seconds"))
                            + "  |  Indexed: " + juce::String(indexed)
                            + " / " + juce::String(total)
                            + "  (Pending: " + juce::String(pending)
                            + ", Rendered: " + juce::String(rendered)
                            + ", Failed: " + juce::String(failed) + ")"
                            + "  |  " + cur,
                        juce::dontSendNotification);
                }
                else if (total > 0)
                {
                    juce::String details = "Pending: " + juce::String(pending);
                    if (rendered > 0)
                        details += ", Rendered: " + juce::String(rendered);
                    details += ", Failed: " + juce::String(failed);
                    safeThis->indexStatsLabel.setText(
                        "Idle  |  Indexed: " + juce::String(indexed)
                            + " / " + juce::String(total)
                            + "  (" + details + ")",
                        juce::dontSendNotification);
                }
                else
                {
                    safeThis->indexStatsLabel.setText("Idle  |  No presets indexed yet.", juce::dontSendNotification);
                }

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
