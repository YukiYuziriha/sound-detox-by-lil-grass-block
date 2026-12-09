#pragma once

// Flat Signal for the plugin and installer. Neon is the default; the plugin
// remembers its optional Tokyo Night / light setting in %APPDATA%/SerumFinder/ui.json.

#include <JuceHeader.h>
#include <SFBinaryData.h>

namespace sf
{
enum class Theme { Neon, Tokyo, Light };

struct Palette
{
    Theme theme = Theme::Neon;
    bool dark = true;
    juce::Colour bg, surface, surfaceAlt, border, text, muted, faint;
    juce::Colour accent, secondary, accentText, success, warning, danger, serum1, serum2;
};

// Heaven Neon (plug1/source/src/VisualTheme.h).
inline Palette makeDarkPalette()
{
    Palette p;
    p.dark = true;
    p.bg = juce::Colour(0xff090d17);
    p.surface = juce::Colour(0xff111827);
    p.surfaceAlt = juce::Colour(0xff0c1220);
    p.border = juce::Colour(0xff2b3a53);
    p.text = juce::Colour(0xfff1f5ff);
    p.muted = juce::Colour(0xff9eafc8);
    p.accent = juce::Colour(0xffff4ca0);
    p.secondary = juce::Colour(0xff64f5e3);
    p.faint = p.muted.interpolatedWith(p.bg, 0.30f);
    p.accentText = p.bg;
    p.success = p.secondary;
    p.warning = juce::Colour(0xffe0af68);
    p.danger = juce::Colour(0xffff788e);
    p.serum1 = p.secondary;
    p.serum2 = p.accent;
    return p;
}

// Tokyo Night, the Zed-style palette used before Neon.
inline Palette makeTokyoPalette()
{
    Palette p;
    p.theme = Theme::Tokyo;
    p.bg = juce::Colour(0xff1a1b26);
    p.surface = juce::Colour(0xff16161e);
    p.surfaceAlt = juce::Colour(0xff24283b);
    p.border = juce::Colour(0xff343b58);
    p.text = juce::Colour(0xffc0caf5);
    p.muted = juce::Colour(0xffa9b1d6);
    p.faint = juce::Colour(0xff737aa2);
    p.accent = juce::Colour(0xff7aa2f7);
    p.secondary = p.accent;
    p.accentText = juce::Colour(0xff16161e);
    p.success = juce::Colour(0xff9ece6a);
    p.warning = juce::Colour(0xffe0af68);
    p.danger = juce::Colour(0xfff7768e);
    p.serum1 = juce::Colour(0xff3b9cf2);
    p.serum2 = juce::Colour(0xffa070f5);
    return p;
}

inline Palette makeLightPalette()
{
    Palette p;
    p.theme = Theme::Light;
    p.dark = false;
    p.bg = juce::Colour(0xffe1e2e7);
    p.surface = juce::Colours::white;
    p.surfaceAlt = juce::Colour(0xffd5d6db);
    p.border = juce::Colour(0xffb7bfd5);
    p.text = juce::Colour(0xff343b58);
    p.muted = juce::Colour(0xff515b7b);
    p.faint = juce::Colour(0xff747c96);
    p.accent = juce::Colour(0xff34548a);
    p.secondary = juce::Colour(0xff176c66);
    p.accentText = juce::Colours::white;
    p.success = juce::Colour(0xff385f0d);
    p.warning = juce::Colour(0xff805315);
    p.danger = juce::Colour(0xff8c4351);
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

inline Palette makePalette(Theme t)
{
    return t == Theme::Tokyo ? makeTokyoPalette() : t == Theme::Light ? makeLightPalette() : makeDarkPalette();
}

inline Theme nextTheme(Theme t)
{
    return t == Theme::Neon ? Theme::Tokyo : t == Theme::Tokyo ? Theme::Light : Theme::Neon;
}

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

inline Theme loadThemePreference()
{
    auto v = juce::JSON::parse(uiSettingsFile());
    if (auto* obj = v.getDynamicObject())
    {
        const auto t = obj->getProperty("plugin_theme").toString();
        return t == "light" ? Theme::Light : t == "tokyo" ? Theme::Tokyo : Theme::Neon;
    }
    return Theme::Neon;
}

inline void saveThemePreference(Theme t)
{
    auto f = uiSettingsFile();
    f.getParentDirectory().createDirectory();
    auto v = juce::JSON::parse(f);
    auto* obj = v.getDynamicObject();
    if (obj == nullptr)
        v = juce::var(obj = new juce::DynamicObject());
    obj->setProperty("plugin_theme", t == Theme::Light ? "light" : t == Theme::Tokyo ? "tokyo" : "dark");
    f.replaceWithText(juce::JSON::toString(v, false));
}

inline juce::Font font(float height, bool bold = false)
{
    static const auto regularFace = juce::Typeface::createSystemTypefaceFor(
        SFBinaryData::LilexRegular_ttf, static_cast<size_t>(SFBinaryData::LilexRegular_ttfSize));
    static const auto boldFace = juce::Typeface::createSystemTypefaceFor(
        SFBinaryData::LilexBold_ttf, static_cast<size_t>(SFBinaryData::LilexBold_ttfSize));
    const auto& face = bold ? boldFace : regularFace;
    const auto heightToUse = juce::jmax(1.0f, height);
    if (face != nullptr)
        return juce::Font(juce::FontOptions(face).withHeight(heightToUse));
    return juce::Font(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), heightToUse,
                                         bold ? juce::Font::bold : juce::Font::plain));
}

// Button roles, set with button.getProperties().set(sf::kRole, ...)
static const juce::Identifier kRole { "sfRole" };
static const juce::String kPrimary { "primary" }, kGhost { "ghost" }, kDanger { "danger" }, kLink { "link" };

inline juce::String roleOf(const juce::Component& c) { return c.getProperties()[kRole].toString(); }

class LookAndFeel : public juce::LookAndFeel_V4
{
public:
    explicit LookAndFeel(bool dark = true) { setDark(dark); }

    const Palette& palette() const { return pal; }
    bool isDark() const { return pal.dark; }

    void setDark(bool dark) { setTheme(dark ? Theme::Neon : Theme::Light); }

    void setTheme(Theme t)
    {
        pal = makePalette(t);
        const bool dark = pal.dark;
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
        setColour(juce::TooltipWindow::backgroundColourId, pal.surface);
        setColour(juce::TooltipWindow::outlineColourId, pal.border);
        setColour(juce::TooltipWindow::textColourId, pal.text);
    }

    juce::Font getTextButtonFont(juce::TextButton& b, int buttonHeight) override
    {
        const bool strong = roleOf(b) == kPrimary;
        return font(juce::jmin(13.5f, buttonHeight * 0.55f), strong);
    }

    void drawButtonBackground(juce::Graphics& g, juce::Button& b, const juce::Colour& explicitColour,
                              bool highlighted, bool down) override
    {
        const auto r = b.getLocalBounds();
        const auto role = roleOf(b);
        const bool enabled = b.isEnabled();
        const bool focus = b.hasKeyboardFocus(false);
        if (role == kLink)
        {
            if (focus)
            {
                g.setColour(pal.secondary);
                g.drawRect(r, 1);
            }
            return;
        }

        const bool active = role.isEmpty() && b.getToggleState();
        const auto signal = role == kDanger ? pal.danger : pal.accent;
        auto fill = b.isColourSpecified(juce::TextButton::buttonColourId) ? explicitColour : pal.surfaceAlt;
        if (enabled && (active || role == kPrimary))
            fill = fill.interpolatedWith(signal, down ? 0.24f : highlighted ? 0.17f : 0.08f);
        else if (enabled && (down || highlighted))
            fill = fill.interpolatedWith(pal.border, down ? 0.55f : 0.30f);

        g.setColour(fill);
        g.fillRect(r);
        g.setColour(focus ? pal.secondary : enabled && (active || role == kPrimary || role == kDanger) ? signal : pal.border);
        g.drawRect(r, 1);
    }

    void drawButtonText(juce::Graphics& g, juce::TextButton& b, bool highlighted, bool) override
    {
        const auto role = roleOf(b);
        juce::Colour c = pal.text;
        if (role == kPrimary || (role.isEmpty() && b.getToggleState()))
            c = pal.accent;
        else if (role == kDanger)
            c = pal.danger;
        else if (role == kLink)
            c = highlighted ? pal.text : pal.muted;
        else if (role.isEmpty() && b.isColourSpecified(juce::TextButton::textColourOffId))
            c = b.findColour(juce::TextButton::textColourOffId);
        if (!b.isEnabled())
            c = c.withMultipliedAlpha(0.5f);

        g.setFont(getTextButtonFont(b, b.getHeight()));
        g.setColour(c);
        g.drawFittedText(b.getButtonText(), b.getLocalBounds().reduced(4, 2), juce::Justification::centred, 1);
        if (role == kLink && highlighted)
        {
            auto w = juce::GlyphArrangement::getStringWidth(g.getCurrentFont(), b.getButtonText());
            auto r = b.getLocalBounds().toFloat();
            g.fillRect(r.getCentreX() - w * 0.5f, r.getBottom() - 6.0f, w, 1.0f);
        }
    }

    void drawToggleButton(juce::Graphics& g, juce::ToggleButton& b, bool highlighted, bool) override
    {
        const float box = 14.0f;
        auto r = b.getLocalBounds().toFloat();
        juce::Rectangle<float> tick(r.getX() + 1.0f, r.getCentreY() - box * 0.5f, box, box);
        const bool on = b.getToggleState();
        const auto mark = b.isEnabled() ? pal.secondary : pal.faint;
        g.setColour(highlighted && b.isEnabled() ? pal.surface : pal.surfaceAlt);
        g.fillRect(tick);
        g.setColour(b.hasKeyboardFocus(false) ? pal.accent : on ? mark : pal.border);
        g.drawRect(tick, 1.0f);
        if (on)
        {
            juce::Path p;
            p.startNewSubPath(tick.getX() + 3.5f, tick.getCentreY());
            p.lineTo(tick.getX() + 6.0f, tick.getBottom() - 4.0f);
            p.lineTo(tick.getRight() - 3.0f, tick.getY() + 4.0f);
            g.setColour(mark);
            g.strokePath(p, juce::PathStrokeType(1.5f));
        }
        g.setColour(b.isEnabled() ? pal.text : pal.faint);
        g.setFont(font(13.0f));
        g.drawFittedText(b.getButtonText(), b.getLocalBounds().withTrimmedLeft((int) box + 6), juce::Justification::centredLeft, 1);
    }

    void fillTextEditorBackground(juce::Graphics& g, int w, int h, juce::TextEditor& ed) override
    {
        g.setColour(ed.findColour(juce::TextEditor::backgroundColourId));
        g.fillRect(0, 0, w, h);
    }

    void drawTextEditorOutline(juce::Graphics& g, int w, int h, juce::TextEditor& ed) override
    {
        const bool focus = ed.hasKeyboardFocus(true) && !ed.isReadOnly();
        g.setColour(focus ? pal.accent : pal.border);
        g.drawRect(0, 0, w, h, 1);
    }

    void drawComboBox(juce::Graphics& g, int w, int h, bool, int, int, int, int, juce::ComboBox& box) override
    {
        const auto r = juce::Rectangle<int>(0, 0, w, h);
        g.setColour(box.findColour(juce::ComboBox::backgroundColourId));
        g.fillRect(r);
        g.setColour(box.hasKeyboardFocus(true) ? pal.accent : pal.border);
        g.drawRect(r, 1);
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
        juce::Rectangle<float> track((float) x, cy - 1.0f, (float) w, 2.0f);
        g.setColour(pal.border);
        g.fillRect(track);
        g.setColour(s.isEnabled() ? pal.secondary : pal.faint);
        g.fillRect(track.withRight(pos));
        g.fillRect(pos - 2.0f, cy - 5.0f, 4.0f, 10.0f);
    }

    void drawProgressBar(juce::Graphics& g, juce::ProgressBar& bar, int w, int h, double progress,
                         const juce::String& text) override
    {
        auto r = juce::Rectangle<float>(0, 0, (float) w, (float) h);
        g.setColour(bar.findColour(juce::ProgressBar::backgroundColourId));
        g.fillRect(r);
        if (progress > 0.0 && progress <= 1.0)
        {
            g.setColour(bar.findColour(juce::ProgressBar::foregroundColourId));
            g.fillRect(r.withWidth(static_cast<float>(w * progress)));
        }
        else if (progress < 0.0 || progress > 1.0)
        {
            // indeterminate: a sliding segment
            const double t = juce::Time::getMillisecondCounterHiRes() * 0.0006;
            const float segW = w * 0.25f;
            const float x = (float) std::fmod(t, 1.0) * (w + segW) - segW;
            g.setColour(bar.findColour(juce::ProgressBar::foregroundColourId).withAlpha(0.8f));
            g.saveState();
            g.reduceClipRegion(r.toNearestInt());
            g.fillRect(x, 0.0f, segW, (float) h);
            g.restoreState();
            // (no repaint() here: juce::ProgressBar's own timer animates indeterminate bars)
        }
        if (text.isNotEmpty() && h >= 16)
        {
            g.setColour(pal.text);
            g.setFont(font(h * 0.6f));
            g.drawText(text, r, juce::Justification::centred);
        }
    }

    void drawScrollbar(juce::Graphics& g, juce::ScrollBar&, int x, int y, int w, int h, bool vertical,
                       int thumbPos, int thumbSize, bool over, bool) override
    {
        auto thumb = vertical ? juce::Rectangle<float>((float) x + w * 0.3f, (float) thumbPos, w * 0.4f, (float) thumbSize)
                              : juce::Rectangle<float>((float) thumbPos, (float) y + h * 0.3f, (float) thumbSize, h * 0.4f);
        g.setColour(pal.faint.withAlpha(over ? 0.8f : 0.45f));
        g.fillRect(thumb);
    }

    juce::Font getPopupMenuFont() override { return font(14.0f); }
    juce::Font getComboBoxFont(juce::ComboBox& box) override { return font(juce::jmin(13.5f, box.getHeight() * 0.7f)); }
    juce::Font getSliderPopupFont(juce::Slider&) override { return font(13.0f); }
    juce::Label* createSliderTextBox(juce::Slider& slider) override
    {
        auto* label = juce::LookAndFeel_V4::createSliderTextBox(slider);
        label->setFont(font(12.0f));
        return label;
    }
    juce::Font getAlertWindowFont() override { return font(13.0f); }
    juce::Font getAlertWindowMessageFont() override { return font(14.0f); }
    juce::Font getAlertWindowTitleFont() override { return font(17.0f, true); }

    juce::Rectangle<int> getTooltipBounds(const juce::String& text, juce::Point<int> cursor,
                                          juce::Rectangle<int> parent) override
    {
        const auto layout = tooltipLayout(text, juce::jmax(1.0f, juce::jmin(400.0f, parent.getWidth() - 16.0f)));
        const int w = juce::roundToInt(std::ceil(layout.getWidth())) + 16;
        const int h = juce::roundToInt(std::ceil(layout.getHeight())) + 8;
        return juce::Rectangle<int>(cursor.x > parent.getCentreX() ? cursor.x - w - 12 : cursor.x + 24,
                                    cursor.y > parent.getCentreY() ? cursor.y - h - 6 : cursor.y + 6, w, h)
            .constrainedWithin(parent);
    }

    void drawTooltip(juce::Graphics& g, const juce::String& text, int w, int h) override
    {
        g.fillAll(findColour(juce::TooltipWindow::backgroundColourId));
        g.setColour(findColour(juce::TooltipWindow::outlineColourId));
        g.drawRect(0, 0, w, h, 1);
        tooltipLayout(text, juce::jmax(1.0f, w - 16.0f))
            .draw(g, juce::Rectangle<float>(8.0f, 4.0f, w - 16.0f, h - 8.0f));
    }

private:
    juce::TextLayout tooltipLayout(const juce::String& text, float width) const
    {
        juce::AttributedString attributed;
        attributed.append(text, font(13.0f), findColour(juce::TooltipWindow::textColourId));
        juce::TextLayout layout;
        layout.createLayout(attributed, width);
        return layout;
    }

    Palette pal;
};

// Compact sun/moon toggle used in both headers.
class ThemeToggle : public juce::Button
{
public:
    ThemeToggle() : juce::Button("Theme") { setTooltip("Switch theme: Neon, Tokyo Night, light"); }

    void paintButton(juce::Graphics& g, bool highlighted, bool) override
    {
        auto* lf = dynamic_cast<LookAndFeel*>(&getLookAndFeel());
        const Palette p = lf != nullptr ? lf->palette() : makeDarkPalette();
        auto r = getLocalBounds().toFloat().reduced(1.0f);
        g.setColour(highlighted ? p.surfaceAlt.contrasting(0.05f) : p.surfaceAlt);
        g.fillRect(r);
        g.setColour(hasKeyboardFocus(false) ? p.secondary : p.border);
        g.drawRect(r, 1.0f);

        const auto c = r.getCentre();
        const float s = r.getWidth() * 0.2f;
        g.setColour(p.theme == Theme::Tokyo ? p.accent : p.text);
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
