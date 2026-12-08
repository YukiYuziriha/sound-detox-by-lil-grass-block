#pragma once

// Shared look for the Serum Finder plugin and SerumFinderSetup.exe:
// two palettes (dark / light), a LookAndFeel that draws every stock control from the
// active palette, and the theme choice persisted in %APPDATA%/SerumFinder/ui.json so the
// plugin remembers the user's choice (dark by default); the installer always opens light.

#include <JuceHeader.h>

namespace sf
{
struct Palette
{
    bool dark = true;
    juce::Colour bg, surface, surfaceAlt, border, text, muted, faint;
    juce::Colour accent, accentText, success, warning, danger, serum1, serum2;
};

inline Palette makeDarkPalette()
{
    Palette p;
    p.dark = true;
    p.bg = juce::Colour(0xff0f1115);
    p.surface = juce::Colour(0xff181b22);
    p.surfaceAlt = juce::Colour(0xff21252e);
    p.border = juce::Colour(0xff2c313c);
    p.text = juce::Colour(0xffeef1f6);
    p.muted = juce::Colour(0xff9aa3b2);
    p.faint = juce::Colour(0xff5d6573);
    p.accent = juce::Colour(0xff7c8cff);
    p.accentText = juce::Colours::white;
    p.success = juce::Colour(0xff3ddc97);
    p.warning = juce::Colour(0xfff5b84a);
    p.danger = juce::Colour(0xfff26d6d);
    p.serum1 = juce::Colour(0xff3b9cf2);
    p.serum2 = juce::Colour(0xffa070f5);
    return p;
}

inline Palette makeLightPalette()
{
    Palette p;
    p.dark = false;
    p.bg = juce::Colour(0xfff4f5f8);
    p.surface = juce::Colours::white;
    p.surfaceAlt = juce::Colour(0xffeceef3);
    p.border = juce::Colour(0xffdcdfe6);
    p.text = juce::Colour(0xff161a22);
    p.muted = juce::Colour(0xff5c6473);
    p.faint = juce::Colour(0xff9aa1ad);
    p.accent = juce::Colour(0xff4f5ff0);
    p.accentText = juce::Colours::white;
    p.success = juce::Colour(0xff12a26b);
    p.warning = juce::Colour(0xffc7861a);
    p.danger = juce::Colour(0xffd64545);
    p.serum1 = juce::Colour(0xff1f7fd6);
    p.serum2 = juce::Colour(0xff7d4ee0);
    return p;
}

// Logo colours (plugin/Resources/*.svg). The icon plate stays dark in both themes;
// only the lockup text follows the theme.
namespace brand
{
const juce::Colour plate { 0xff0e0f13 };      // icon square, dark background
const juce::Colour paper { 0xfff4f4f0 };      // light background
const juce::Colour lime { 0xffc6f432 };       // ring + handle
const juce::Colour wave { 0xfff4f4f0 };       // waveform inside the ring
const juce::Colour titleOnLight { 0xff0e0f13 };
const juce::Colour titleOnDark { 0xfff4f4f0 };
const juce::Colour subtitleOnLight { 0xff4a4d57 };
const juce::Colour subtitleOnDark { 0xffa0a3ad };
} // namespace brand

inline juce::File appDataDir()
{
    auto base = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
#if JUCE_MAC
    base = base.getChildFile("Application Support");
#endif
    return base.getChildFile("SerumFinder");
}

inline juce::File uiSettingsFile()
{
    return appDataDir().getChildFile("ui.json");
}

inline bool loadDarkPreference()
{
    auto v = juce::JSON::parse(uiSettingsFile());
    if (auto* obj = v.getDynamicObject())
        return obj->getProperty("plugin_theme").toString() != "light";
    return true;  // dark by default
}

inline void saveDarkPreference(bool dark)
{
    auto f = uiSettingsFile();
    f.getParentDirectory().createDirectory();
    auto v = juce::JSON::parse(f);
    auto* obj = v.getDynamicObject();
    if (obj == nullptr)
        v = juce::var(obj = new juce::DynamicObject());
    obj->setProperty("plugin_theme", dark ? "dark" : "light");
    f.replaceWithText(juce::JSON::toString(v, false));
}

// Button roles, set with button.getProperties().set(sf::kRole, ...)
static const juce::Identifier kRole { "sfRole" };
static const juce::String kPrimary { "primary" }, kGhost { "ghost" }, kDanger { "danger" }, kLink { "link" };
static const juce::String kDonate { "donate" };  // gold, for the support / donate buttons only

inline juce::String roleOf(const juce::Component& c) { return c.getProperties()[kRole].toString(); }

// Coin gold for donate buttons and the header coin. Same in both themes, a touch deeper on light.
struct Gold
{
    juce::Colour top, bottom, rim, ink;
};

inline Gold goldFor(bool dark)
{
    if (dark)
        return { juce::Colour(0xffffd76a), juce::Colour(0xfff2b233), juce::Colour(0xffb57a12), juce::Colour(0xff3a2600) };
    return { juce::Colour(0xfffbd05a), juce::Colour(0xffe7a521), juce::Colour(0xffa86c0c), juce::Colour(0xff3a2600) };
}

class LookAndFeel : public juce::LookAndFeel_V4
{
public:
    explicit LookAndFeel(bool dark = true) { setDark(dark); }

    const Palette& palette() const { return pal; }
    bool isDark() const { return pal.dark; }

    void setDark(bool dark)
    {
        pal = dark ? makeDarkPalette() : makeLightPalette();
        auto scheme = dark ? getDarkColourScheme() : getLightColourScheme();
        scheme.setUIColour(ColourScheme::windowBackground, pal.bg);
        scheme.setUIColour(ColourScheme::widgetBackground, pal.surfaceAlt);
        scheme.setUIColour(ColourScheme::menuBackground, pal.surface);
        scheme.setUIColour(ColourScheme::outline, pal.border);
        scheme.setUIColour(ColourScheme::defaultText, pal.text);
        scheme.setUIColour(ColourScheme::defaultFill, pal.accent);
        scheme.setUIColour(ColourScheme::highlightedText, pal.accentText);
        scheme.setUIColour(ColourScheme::highlightedFill, pal.accent);
        scheme.setUIColour(ColourScheme::menuText, pal.text);
        setColourScheme(scheme);

        setColour(juce::ResizableWindow::backgroundColourId, pal.bg);
        setColour(juce::DocumentWindow::textColourId, pal.text);
        setColour(juce::Label::textColourId, pal.text);
        setColour(juce::TextButton::buttonColourId, pal.surfaceAlt);
        setColour(juce::TextButton::buttonOnColourId, pal.accent);
        setColour(juce::TextButton::textColourOffId, pal.text);
        setColour(juce::TextButton::textColourOnId, pal.accentText);
        setColour(juce::ToggleButton::textColourId, pal.text);
        setColour(juce::ToggleButton::tickColourId, pal.accentText);
        setColour(juce::ToggleButton::tickDisabledColourId, pal.faint);
        setColour(juce::TextEditor::backgroundColourId, pal.surfaceAlt);
        setColour(juce::TextEditor::textColourId, pal.text);
        setColour(juce::TextEditor::outlineColourId, pal.border);
        setColour(juce::TextEditor::focusedOutlineColourId, pal.accent);
        setColour(juce::TextEditor::highlightColourId, pal.accent.withAlpha(0.35f));
        setColour(juce::CaretComponent::caretColourId, pal.text);
        setColour(juce::ComboBox::backgroundColourId, pal.surfaceAlt);
        setColour(juce::ComboBox::textColourId, pal.text);
        setColour(juce::ComboBox::outlineColourId, pal.border);
        setColour(juce::ComboBox::arrowColourId, pal.muted);
        setColour(juce::PopupMenu::backgroundColourId, pal.surface);
        setColour(juce::PopupMenu::textColourId, pal.text);
        setColour(juce::PopupMenu::highlightedBackgroundColourId, pal.accent);
        setColour(juce::PopupMenu::highlightedTextColourId, pal.accentText);
        setColour(juce::ListBox::backgroundColourId, juce::Colours::transparentBlack);
        setColour(juce::ListBox::outlineColourId, juce::Colours::transparentBlack);
        setColour(juce::ScrollBar::thumbColourId, pal.faint.withAlpha(0.6f));
        setColour(juce::Slider::thumbColourId, pal.accent);
        setColour(juce::Slider::trackColourId, pal.accent);
        setColour(juce::Slider::backgroundColourId, pal.surfaceAlt);
        setColour(juce::Slider::textBoxTextColourId, pal.text);
        setColour(juce::Slider::textBoxBackgroundColourId, pal.surfaceAlt);
        setColour(juce::Slider::textBoxOutlineColourId, pal.border);
        setColour(juce::ProgressBar::backgroundColourId, pal.surfaceAlt);
        setColour(juce::ProgressBar::foregroundColourId, pal.accent);
        setColour(juce::AlertWindow::backgroundColourId, pal.surface);
        setColour(juce::AlertWindow::textColourId, pal.text);
        setColour(juce::AlertWindow::outlineColourId, pal.border);
    }

    juce::Font getTextButtonFont(juce::TextButton& b, int buttonHeight) override
    {
        const bool strong = roleOf(b) == kPrimary || roleOf(b) == kDonate;
        return juce::Font(juce::FontOptions(juce::jmin(15.0f, buttonHeight * 0.45f), strong ? juce::Font::bold : juce::Font::plain));
    }

    void drawButtonBackground(juce::Graphics& g, juce::Button& b, const juce::Colour& explicitColour,
                              bool highlighted, bool down) override
    {
        auto r = b.getLocalBounds().toFloat().reduced(0.5f);
        const auto role = roleOf(b);
        const float radius = juce::jmin(8.0f, r.getHeight() * 0.3f);
        if (role == kLink)
            return;

        if (role == kDonate)
        {
            // Vertical gold gradient with a darker rim, so the donate buttons read as "coin".
            const auto gold = goldFor(pal.dark);
            auto top = gold.top, bottom = gold.bottom;
            if (!b.isEnabled())
                top = top.withMultipliedAlpha(0.45f), bottom = bottom.withMultipliedAlpha(0.45f);
            else if (down)
                top = top.darker(0.15f), bottom = bottom.darker(0.15f);
            else if (highlighted)
                top = top.brighter(0.12f), bottom = bottom.brighter(0.12f);
            g.setGradientFill(juce::ColourGradient(top, r.getX(), r.getY(), bottom, r.getX(), r.getBottom(), false));
            g.fillRoundedRectangle(r, radius);
            g.setColour(gold.rim.withAlpha(0.9f));
            g.drawRoundedRectangle(r.reduced(0.5f), radius, 1.0f);
            return;
        }

        juce::Colour fill;
        juce::Colour outline = juce::Colours::transparentBlack;
        if (role == kPrimary)
            fill = pal.accent;
        else if (role == kDanger)
            fill = pal.danger.withAlpha(pal.dark ? 0.18f : 0.12f);
        else if (role == kGhost)
        {
            fill = juce::Colours::transparentBlack;
            outline = pal.border;
        }
        else
        {
            const bool custom = b.isColourSpecified(juce::TextButton::buttonColourId);
            fill = custom ? explicitColour : pal.surfaceAlt;
            if (b.getToggleState())
                fill = pal.accent;
        }

        if (!b.isEnabled())
            fill = fill.withMultipliedAlpha(0.45f);
        else if (down)
            fill = fill.isTransparent() ? pal.surfaceAlt : fill.darker(0.12f);
        else if (highlighted)
            fill = fill.isTransparent() ? pal.surfaceAlt.withAlpha(0.7f) : (pal.dark ? fill.brighter(0.08f) : fill.darker(0.04f));

        g.setColour(fill);
        g.fillRoundedRectangle(r, radius);
        if (!outline.isTransparent())
        {
            g.setColour(outline);
            g.drawRoundedRectangle(r, radius, 1.0f);
        }
    }

    void drawButtonText(juce::Graphics& g, juce::TextButton& b, bool highlighted, bool) override
    {
        const auto role = roleOf(b);
        juce::Colour c = pal.text;
        if (role == kPrimary || (role.isEmpty() && b.getToggleState()))
            c = pal.accentText;
        else if (role == kDanger)
            c = pal.danger;
        else if (role == kDonate)
            c = goldFor(pal.dark).ink;
        else if (role == kLink)
            c = highlighted ? pal.text : pal.muted;
        else if (role.isEmpty() && b.isColourSpecified(juce::TextButton::textColourOffId))
            c = b.findColour(juce::TextButton::textColourOffId);
        if (!b.isEnabled())
            c = c.withMultipliedAlpha(0.5f);

        g.setFont(getTextButtonFont(b, b.getHeight()));
        g.setColour(c);
        g.drawFittedText(b.getButtonText(), b.getLocalBounds().reduced(8, 2), juce::Justification::centred, 1);
        if (role == kLink && highlighted)
        {
            auto w = g.getCurrentFont().getStringWidthFloat(b.getButtonText());
            auto r = b.getLocalBounds().toFloat();
            g.fillRect(r.getCentreX() - w * 0.5f, r.getBottom() - 6.0f, w, 1.0f);
        }
    }

    void drawToggleButton(juce::Graphics& g, juce::ToggleButton& b, bool highlighted, bool) override
    {
        const float box = 18.0f;
        auto r = b.getLocalBounds().toFloat();
        juce::Rectangle<float> tick(r.getX() + 1.0f, r.getCentreY() - box * 0.5f, box, box);
        const bool on = b.getToggleState();
        g.setColour(on ? pal.accent : (highlighted ? pal.surfaceAlt.brighter(0.05f) : pal.surfaceAlt));
        g.fillRoundedRectangle(tick, 5.0f);
        if (!on)
        {
            g.setColour(pal.border);
            g.drawRoundedRectangle(tick.reduced(0.5f), 5.0f, 1.0f);
        }
        else
        {
            juce::Path p;
            p.startNewSubPath(tick.getX() + 4.5f, tick.getCentreY() + 0.5f);
            p.lineTo(tick.getX() + 7.8f, tick.getBottom() - 5.0f);
            p.lineTo(tick.getRight() - 4.0f, tick.getY() + 5.0f);
            g.setColour(pal.accentText);
            g.strokePath(p, juce::PathStrokeType(2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }
        g.setColour(b.isEnabled() ? pal.text : pal.faint);
        g.setFont(juce::Font(juce::FontOptions(14.0f)));
        g.drawFittedText(b.getButtonText(), b.getLocalBounds().withTrimmedLeft((int) box + 10), juce::Justification::centredLeft, 2);
    }

    void fillTextEditorBackground(juce::Graphics& g, int w, int h, juce::TextEditor& ed) override
    {
        g.setColour(ed.findColour(juce::TextEditor::backgroundColourId));
        g.fillRoundedRectangle(juce::Rectangle<float>(0, 0, (float) w, (float) h), 6.0f);
    }

    void drawTextEditorOutline(juce::Graphics& g, int w, int h, juce::TextEditor& ed) override
    {
        const bool focus = ed.hasKeyboardFocus(true) && !ed.isReadOnly();
        g.setColour(focus ? pal.accent : pal.border);
        g.drawRoundedRectangle(juce::Rectangle<float>(0.5f, 0.5f, w - 1.0f, h - 1.0f), 6.0f, focus ? 1.5f : 1.0f);
    }

    void drawComboBox(juce::Graphics& g, int w, int h, bool, int, int, int, int, juce::ComboBox& box) override
    {
        auto r = juce::Rectangle<float>(0, 0, (float) w, (float) h).reduced(0.5f);
        g.setColour(box.findColour(juce::ComboBox::backgroundColourId));
        g.fillRoundedRectangle(r, 6.0f);
        g.setColour(box.hasKeyboardFocus(true) ? pal.accent : pal.border);
        g.drawRoundedRectangle(r, 6.0f, 1.0f);
        juce::Path arrow;
        const float cx = w - 14.0f, cy = h * 0.5f;
        arrow.startNewSubPath(cx - 4.0f, cy - 2.0f);
        arrow.lineTo(cx, cy + 2.5f);
        arrow.lineTo(cx + 4.0f, cy - 2.0f);
        g.setColour(pal.muted);
        g.strokePath(arrow, juce::PathStrokeType(1.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    void drawLinearSlider(juce::Graphics& g, int x, int y, int w, int h, float pos, float, float,
                          juce::Slider::SliderStyle style, juce::Slider& s) override
    {
        if (style != juce::Slider::LinearHorizontal)
        {
            LookAndFeel_V4::drawLinearSlider(g, x, y, w, h, pos, 0, 0, style, s);
            return;
        }
        const float cy = y + h * 0.5f;
        juce::Rectangle<float> track((float) x, cy - 2.0f, (float) w, 4.0f);
        g.setColour(pal.surfaceAlt.contrasting(0.06f));
        g.fillRoundedRectangle(track, 2.0f);
        g.setColour(pal.accent);
        g.fillRoundedRectangle(track.withRight(pos), 2.0f);
        g.setColour(pal.dark ? juce::Colours::white : pal.accent);
        g.fillEllipse(pos - 7.0f, cy - 7.0f, 14.0f, 14.0f);
        if (!pal.dark)
        {
            g.setColour(juce::Colours::white);
            g.fillEllipse(pos - 4.0f, cy - 4.0f, 8.0f, 8.0f);
        }
    }

    void drawProgressBar(juce::Graphics& g, juce::ProgressBar& bar, int w, int h, double progress,
                         const juce::String& text) override
    {
        auto r = juce::Rectangle<float>(0, 0, (float) w, (float) h);
        const float radius = h * 0.5f;
        g.setColour(pal.surfaceAlt.contrasting(pal.dark ? 0.04f : 0.03f));
        g.fillRoundedRectangle(r, radius);
        if (progress >= 0.0 && progress <= 1.0)
        {
            g.setColour(bar.findColour(juce::ProgressBar::foregroundColourId));
            g.fillRoundedRectangle(r.withWidth(juce::jmax((float) h, (float) (w * progress))), radius);
        }
        else
        {
            // indeterminate: a sliding segment
            const double t = juce::Time::getMillisecondCounterHiRes() * 0.0006;
            const float segW = w * 0.25f;
            const float x = (float) std::fmod(t, 1.0) * (w + segW) - segW;
            g.setColour(bar.findColour(juce::ProgressBar::foregroundColourId).withAlpha(0.8f));
            g.saveState();
            g.reduceClipRegion(r.toNearestInt());
            g.fillRoundedRectangle(x, 0.0f, segW, (float) h, radius);
            g.restoreState();
            // (no repaint() here: juce::ProgressBar's own timer animates indeterminate bars)
        }
        if (text.isNotEmpty() && h >= 16)
        {
            g.setColour(pal.text);
            g.setFont(juce::Font(juce::FontOptions(h * 0.6f)));
            g.drawText(text, r, juce::Justification::centred);
        }
    }

    void drawScrollbar(juce::Graphics& g, juce::ScrollBar&, int x, int y, int w, int h, bool vertical,
                       int thumbPos, int thumbSize, bool over, bool) override
    {
        auto thumb = vertical ? juce::Rectangle<float>((float) x + w * 0.3f, (float) thumbPos, w * 0.4f, (float) thumbSize)
                              : juce::Rectangle<float>((float) thumbPos, (float) y + h * 0.3f, (float) thumbSize, h * 0.4f);
        g.setColour(pal.faint.withAlpha(over ? 0.8f : 0.45f));
        g.fillRoundedRectangle(thumb, juce::jmin(thumb.getWidth(), thumb.getHeight()) * 0.5f);
    }

    juce::Font getAlertWindowMessageFont() override { return juce::Font(juce::FontOptions(14.0f)); }
    juce::Font getAlertWindowTitleFont() override { return juce::Font(juce::FontOptions(17.0f, juce::Font::bold)); }

private:
    Palette pal;
};

// Small round sun/moon toggle used in both headers.
// News and updates. The header logo in the plugin and in the setup opens it.
inline const char* const kTelegramUrl = "https://t.me/serumfinder";

// Round coin button next to the theme toggle; opens the About panel (credits + donate buttons).
class InfoButton : public juce::Button
{
public:
    InfoButton() : juce::Button("About") { setTooltip("About Serum Finder / support the project"); }

    void paintButton(juce::Graphics& g, bool highlighted, bool down) override
    {
        auto* lf = dynamic_cast<LookAndFeel*>(&getLookAndFeel());
        const Palette p = lf != nullptr ? lf->palette() : makeDarkPalette();
        auto r = getLocalBounds().toFloat().reduced(1.0f);
        g.setColour(highlighted ? p.surfaceAlt.contrasting(0.05f) : p.surfaceAlt);
        g.fillEllipse(r);
        g.setColour(p.border);
        g.drawEllipse(r.reduced(0.5f), 1.0f);

        // Coin: gold disc with a darker rim, an inner ring and a "$".
        const auto gold = goldFor(p.dark);
        auto coin = r.reduced(r.getWidth() * 0.2f);
        auto top = gold.top, bottom = gold.bottom;
        if (down)
            top = top.darker(0.15f), bottom = bottom.darker(0.15f);
        else if (highlighted)
            top = top.brighter(0.12f), bottom = bottom.brighter(0.12f);
        g.setGradientFill(juce::ColourGradient(top, coin.getX(), coin.getY(), bottom, coin.getX(), coin.getBottom(), false));
        g.fillEllipse(coin);
        g.setColour(gold.rim);
        g.drawEllipse(coin.reduced(0.5f), 1.0f);
        g.setColour(gold.rim.withAlpha(0.55f));
        g.drawEllipse(coin.reduced(coin.getWidth() * 0.16f), 0.8f);

        g.setColour(gold.ink);
        g.setFont(juce::Font(juce::FontOptions(coin.getHeight() * 0.62f, juce::Font::bold)));
        g.drawText("$", coin.translated(0.0f, 0.5f), juce::Justification::centred, false);
    }
};

class ThemeToggle : public juce::Button
{
public:
    ThemeToggle() : juce::Button("Theme") { setTooltip("Switch light / dark theme"); }

    void paintButton(juce::Graphics& g, bool highlighted, bool) override
    {
        auto* lf = dynamic_cast<LookAndFeel*>(&getLookAndFeel());
        const Palette p = lf != nullptr ? lf->palette() : makeDarkPalette();
        auto r = getLocalBounds().toFloat().reduced(1.0f);
        g.setColour(highlighted ? p.surfaceAlt.contrasting(0.05f) : p.surfaceAlt);
        g.fillEllipse(r);
        g.setColour(p.border);
        g.drawEllipse(r.reduced(0.5f), 1.0f);

        const auto c = r.getCentre();
        const float s = r.getWidth() * 0.2f;
        g.setColour(p.text);
        if (p.dark)
        {
            // moon: disc with an offset bite (shows "dark" is on; click for light)
            juce::Path moon;
            moon.addEllipse(c.x - s * 1.3f, c.y - s * 1.3f, s * 2.6f, s * 2.6f);
            juce::Path bite;
            bite.addEllipse(c.x - s * 0.5f, c.y - s * 1.9f, s * 2.6f, s * 2.6f);
            moon.setUsingNonZeroWinding(false);
            moon.addPath(bite);
            g.saveState();
            g.reduceClipRegion(moon);
            g.fillEllipse(c.x - s * 1.3f, c.y - s * 1.3f, s * 2.6f, s * 2.6f);
            g.restoreState();
        }
        else
        {
            g.fillEllipse(c.x - s * 0.8f, c.y - s * 0.8f, s * 1.6f, s * 1.6f);
            for (int i = 0; i < 8; ++i)
            {
                const float a = juce::MathConstants<float>::twoPi * i / 8.0f;
                g.drawLine(c.x + std::cos(a) * s * 1.25f, c.y + std::sin(a) * s * 1.25f,
                           c.x + std::cos(a) * s * 1.75f, c.y + std::sin(a) * s * 1.75f, 1.4f);
            }
        }
    }
};
} // namespace sf
