#pragma once

// About panel shared by the plugin / desktop app and SerumFinderSetup: version, credits and the
// GitHub / Telegram channel buttons, drawn as a card over the dimmed window.
// Both open it from their header logo; keep one copy so the two never drift apart.

#include <JuceHeader.h>
#include <functional>
#include "SFTheme.h"
#include "SFLogo.h"

namespace sf
{
inline const char* const kRepoUrl = "https://github.com/eternalyouthy/serum-finder";
inline const char* const kMaintainerUrl = "https://github.com/eternalyouthy";
inline const char* const kCoffeeUrl = "https://buymeacoffee.com/serumfinder";
inline const char* const kDonateRubUrl = "https://t.me/tribute/app?startapp=dVQJ";

class AboutOverlay : public juce::Component
{
public:
    // paletteFn returns the window's current palette (it changes with the theme toggle);
    // onClose is called from Close, Esc or a click on the backdrop (remove the overlay
    // asynchronously: it is called from inside the overlay's own handlers).
    AboutOverlay(std::function<Palette()> paletteFn, std::function<void()> onCloseFn)
        : paletteOf(std::move(paletteFn)), onClose(std::move(onCloseFn))
    {
        setWantsKeyboardFocus(true);
        githubBtn.getProperties().set(kRole, kPrimary);
        githubBtn.onClick = [] { juce::URL(kRepoUrl).launchInDefaultBrowser(); };
        telegramBtn.getProperties().set(kRole, kPrimary);
        telegramBtn.onClick = [] { juce::URL(kTelegramUrl).launchInDefaultBrowser(); };
        closeBtn.getProperties().set(kRole, kGhost);
        closeBtn.onClick = [this] { close(); };
        coffeeBtn.getProperties().set(kRole, kDonate);
        coffeeBtn.onClick = [] { juce::URL(kCoffeeUrl).launchInDefaultBrowser(); };
        donateRubBtn.getProperties().set(kRole, kDonate);
        donateRubBtn.onClick = [] { juce::URL(kDonateRubUrl).launchInDefaultBrowser(); };
        addAndMakeVisible(coffeeBtn);
        addAndMakeVisible(donateRubBtn);
        addAndMakeVisible(githubBtn);
        addAndMakeVisible(telegramBtn);
        addAndMakeVisible(closeBtn);
    }

    void resized() override
    {
        // Bottom row: GitHub left, Telegram Channel centred, Close right.
        // Row above it: the two donate buttons, centred, same height as the bottom row.
        auto area = cardBounds().reduced((int) kPad);
        auto buttons = area.removeFromBottom((int) kButtonsH);
        area.removeFromBottom((int) kGapBetweenRows);
        auto donateRow = area.removeFromBottom((int) kButtonsH);
        githubBtn.setBounds(buttons.removeFromLeft(96));
        closeBtn.setBounds(buttons.removeFromRight(90));
        telegramBtn.setBounds(cardBounds().withSizeKeepingCentre(160, (int) kButtonsH).withY(buttons.getY()));

        // Full width of the bottom row: starts at GitHub's left edge, ends at Close's right edge.
        const int donateGap = 12;
        const int donateW = (donateRow.getWidth() - donateGap) / 2;
        coffeeBtn.setBounds(donateRow.removeFromLeft(donateW));
        donateRubBtn.setBounds(donateRow.removeFromRight(donateW));
    }

    void paint(juce::Graphics& g) override
    {
        const auto p = paletteOf();
        g.fillAll(juce::Colours::black.withAlpha(p.dark ? 0.55f : 0.35f));

        auto card = cardBounds().toFloat();
        g.setColour(p.surface);
        g.fillRoundedRectangle(card, 12.0f);
        g.setColour(p.border);
        g.drawRoundedRectangle(card, 12.0f, 1.0f);

        auto r = card.reduced(kPad);
        auto top = r.removeFromTop(kHeaderH);
        Logo::drawAppIcon(g, top.removeFromLeft(44.0f));
        top.removeFromLeft(14.0f);
        g.setColour(p.text);
        g.setFont(juce::Font(juce::FontOptions(21.0f, juce::Font::bold)));
        g.drawText("Serum Finder", top.removeFromTop(24.0f).toNearestInt(), juce::Justification::centredLeft);
        g.setColour(p.muted);
        g.setFont(juce::Font(juce::FontOptions(13.0f)));
        g.drawText("Version " + juce::String(ProjectInfo::versionString), top.toNearestInt(),
                   juce::Justification::centredLeft);

        r.removeFromTop(18.0f);
        // label column = the longest label, labels left-aligned, then a fixed gap before the names
        const auto labelFont = juce::Font(juce::FontOptions(13.0f));
        const juce::StringArray labels { "Idea", "Built by", "ML & upkeep" };
        float labelW = 0.0f;
        for (const auto& l : labels)
            labelW = juce::jmax(labelW, juce::GlyphArrangement::getStringWidth(labelFont, l));
        labelW = std::ceil(labelW);
        auto creditRow = [&](const juce::String& label, const juce::String& value, juce::Rectangle<float>* linkOut) {
            auto row = r.removeFromTop(kRowH);
            g.setColour(p.muted);
            g.setFont(labelFont);
            g.drawText(label, row.removeFromLeft(labelW).toNearestInt(), juce::Justification::centredLeft);
            row.removeFromLeft(24.0f);
            const auto font = juce::Font(juce::FontOptions(13.5f, juce::Font::bold));
            g.setFont(font);
            g.setColour(linkOut != nullptr ? p.accent : p.text);
            g.drawText(value, row.toNearestInt(), juce::Justification::centredLeft);
            if (linkOut != nullptr)
            {
                const float w = juce::GlyphArrangement::getStringWidth(font, value);
                *linkOut = row.withWidth(w);
                if (maintainerHover)
                    g.fillRect(row.getX(), row.getCentreY() + 8.0f, w, 1.0f);
            }
        };
        creditRow(labels[0], "iBenji", nullptr);
        creditRow(labels[1], "Claude & Gemini", nullptr);
        creditRow(labels[2], "eternalyouthy", &maintainerLink);

        r.removeFromTop(14.0f);
        g.setColour(p.border);
        g.fillRect(r.removeFromTop(1.0f));
        r.removeFromTop(12.0f);

        r.removeFromBottom(buttonsBlockH());
        bodyLayout(r.getWidth(), p.muted).draw(g, r);
    }

    void mouseMove(const juce::MouseEvent& e) override
    {
        const bool over = maintainerLink.contains(e.position);
        if (over != maintainerHover)
        {
            maintainerHover = over;
            setMouseCursor(over ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
            repaint();
        }
    }

    void mouseExit(const juce::MouseEvent&) override
    {
        maintainerHover = false;
        setMouseCursor(juce::MouseCursor::NormalCursor);
        repaint();
    }

    void mouseUp(const juce::MouseEvent& e) override
    {
        if (maintainerLink.contains(e.position))
            juce::URL(kMaintainerUrl).launchInDefaultBrowser();
        else if (!cardBounds().contains(e.getPosition()))
            close();  // click on the dimmed backdrop closes the panel
    }

    bool keyPressed(const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::escapeKey)
        {
            close();
            return true;
        }
        return false;
    }

private:
    // Card height follows the text, so the buttons sit right under it at any width.
    static constexpr float kPad = 24.0f, kHeaderH = 44.0f, kRowH = 22.0f, kButtonsH = 34.0f, kGapAboveButtons = 18.0f;
    static constexpr float kGapBetweenRows = 10.0f;
    static constexpr float kBodyFont = 13.0f;

    // gap under the text + donate row + gap + GitHub / Telegram / Close row
    static float buttonsBlockH() { return kGapAboveButtons + kButtonsH + kGapBetweenRows + kButtonsH; }

    static juce::String bodyText()
    {
        return "Works fully offline on your computer - it never goes online and doesn't update itself. "
               "New versions are posted on GitHub, news and updates in the Telegram channel "
               "(buttons below)."
               "\n\n"
               "Added new presets or folders? Open the Libraries & Indexer tab to add folders and index new "
               "presets right inside the plugin. For a new version, download and run the setup from GitHub - "
               "your existing index is kept."
               "\n\n"
               "Found a bug or know a fix? Open an issue or a pull request on GitHub, or write in the Telegram "
               "channel. It is run in Russian, but messages in any language are welcome.";
    }

    static juce::TextLayout bodyLayout(float width, juce::Colour colour)
    {
        juce::AttributedString s;
        s.append(bodyText(), juce::Font(juce::FontOptions(kBodyFont)), colour);
        s.setWordWrap(juce::AttributedString::byWord);
        juce::TextLayout layout;
        layout.createLayout(s, width);
        return layout;
    }

    // header + gap + 3 credit rows + divider block, then the text, then the buttons
    static float contentAboveText() { return kHeaderH + 18.0f + 3.0f * kRowH + 14.0f + 1.0f + 12.0f; }

    juce::Rectangle<int> cardBounds() const
    {
        const int w = juce::jmin(440, getWidth() - 32);
        const float textH = bodyLayout((float) w - 2.0f * kPad, juce::Colours::black).getHeight();
        const int h = (int) std::ceil(2.0f * kPad + contentAboveText() + textH + buttonsBlockH());
        return getLocalBounds().withSizeKeepingCentre(w, juce::jmin(h, getHeight() - 32));
    }

    void close()
    {
        if (onClose)
            onClose();
    }

    std::function<Palette()> paletteOf;
    std::function<void()> onClose;
    juce::TextButton coffeeBtn { "Buy me a coffee" };
    juce::TextButton donateRubBtn { "Donate (RUB/CIS)" };
    juce::TextButton githubBtn { "GitHub" };
    juce::TextButton telegramBtn { "Telegram Channel" };
    juce::TextButton closeBtn { "Close" };
    juce::Rectangle<float> maintainerLink;
    bool maintainerHover { false };

    JUCE_DECLARE_NON_COPYABLE(AboutOverlay)
};
} // namespace sf
