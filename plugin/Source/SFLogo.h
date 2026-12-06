#pragma once

// Sound Detox logo, shared by the plugin and SoundDetoxSetup.exe.
// Geometry follows the 64x64 Detox D in plugin/Resources/logo-mark.svg and app-icon.svg;
// plugin/Resources/make_icons.py draws the same thing for the PNG / ICO files.
//
// Hold it as juce::SharedResourcePointer<sf::Logo>: it owns the embedded Unbounded typefaces,
// and the shared pointer frees them with the last window instead of at DLL unload.

#include <JuceHeader.h>
#include <SFBinaryData.h>

namespace sf
{
class Logo
{
public:
    Logo()
        : extraBold(juce::Typeface::createSystemTypefaceFor(SFBinaryData::UnboundedExtraBold_ttf,
                                                            (size_t) SFBinaryData::UnboundedExtraBold_ttfSize)),
          medium(juce::Typeface::createSystemTypefaceFor(SFBinaryData::UnboundedMedium_ttf,
                                                         (size_t) SFBinaryData::UnboundedMedium_ttfSize))
    {
    }

    // The bare mark (no plate), fitted into the largest centred square of `bounds`.
    static void drawMark(juce::Graphics& g, juce::Rectangle<float> bounds)
    {
        const float size = juce::jmin(bounds.getWidth(), bounds.getHeight());
        if (size <= 0.0f)
            return;

        const float s = size / 64.0f;
        const auto t = juce::AffineTransform::scale(s).translated(bounds.getCentreX() - size * 0.5f,
                                                                  bounds.getCentreY() - size * 0.5f);
        constexpr auto join = juce::PathStrokeType::mitered;
        constexpr auto cap = juce::PathStrokeType::butt;

        juce::Path outline;
        outline.startNewSubPath(17.0f, 13.0f);
        outline.lineTo(37.0f, 13.0f);
        outline.lineTo(49.0f, 25.0f);
        outline.lineTo(49.0f, 39.0f);
        outline.lineTo(37.0f, 51.0f);
        outline.lineTo(17.0f, 51.0f);
        outline.closeSubPath();
        g.setColour(juce::Colour(0xfff1f5ff));
        g.strokePath(outline, juce::PathStrokeType(4.0f * s, join, cap), t);

        juce::Path pulse;
        pulse.startNewSubPath(17.0f, 33.0f);
        pulse.lineTo(26.0f, 33.0f);
        pulse.lineTo(29.0f, 24.0f);
        pulse.lineTo(34.0f, 41.0f);
        pulse.lineTo(38.0f, 33.0f);
        pulse.lineTo(49.0f, 33.0f);
        g.setColour(juce::Colour(0xffff4ca0));
        g.strokePath(pulse, juce::PathStrokeType(3.7f * s, join, cap), t);
    }

    // App icon: the mark on the 64x64 Heaven Neon plate.
    static void drawAppIcon(juce::Graphics& g, juce::Rectangle<float> bounds)
    {
        const float side = juce::jmin(bounds.getWidth(), bounds.getHeight());
        if (side <= 0.0f)
            return;

        const auto sq = bounds.withSizeKeepingCentre(side, side);
        const float s = side / 64.0f;
        g.setColour(juce::Colour(0xff2b3a53));
        g.fillRoundedRectangle(sq, 9.0f * s);
        g.setColour(juce::Colour(0xff090d17));
        g.fillRoundedRectangle(sq.reduced(2.0f * s), 7.0f * s);
        drawMark(g, sq);
    }

    // Horizontal Sound Detox / By Lil Grass Block lockup, left-aligned and vertically
    // centred in `bounds`; shrinks to fit the width. Returns the width it used.
    float drawLockup(juce::Graphics& g, juce::Rectangle<float> bounds, bool isDark) const
    {
        float u = bounds.getHeight() / 200.0f;
        const float natural = lockupWidth(u);
        if (natural > bounds.getWidth())
            u *= bounds.getWidth() / natural;

        const float plate = 200.0f * u;
        const auto sq = juce::Rectangle<float>(bounds.getX(), bounds.getCentreY() - plate * 0.5f, plate, plate);
        drawAppIcon(g, sq);

        auto [title, sub] = lockupText(u);
        const auto tb = title.getBoundingBox(0, -1, true);
        const auto sb = sub.getBoundingBox(0, -1, true);
        const float gap = 10.0f * u;
        const float top = sq.getCentreY() - (tb.getHeight() + gap + sb.getHeight()) * 0.5f;
        const float x = sq.getRight() + 44.0f * u;
        title.moveRangeOfGlyphs(0, -1, x - tb.getX(), top - tb.getY());
        sub.moveRangeOfGlyphs(0, -1, x - sb.getX(), top + tb.getHeight() + gap - sb.getY());

        g.setColour(titleColour(isDark));
        title.draw(g);
        g.setColour(subtitleColour(isDark));
        sub.draw(g);
        return lockupWidth(u);
    }

    float lockupWidthForHeight(float height) const { return lockupWidth(height / 200.0f); }

    // Compact one-line logo for short headers: icon plate + "SOUND DETOX", the icon filling the
    // height of `bounds`. Returns the width it used.
    float drawInline(juce::Graphics& g, juce::Rectangle<float> bounds, bool isDark) const
    {
        const float h = bounds.getHeight();
        const auto sq = juce::Rectangle<float>(bounds.getX(), bounds.getY(), h, h);
        drawAppIcon(g, sq);

        auto [sound, detox] = inlineText(h);
        const auto sb = sound.getBoundingBox(0, -1, true);
        const auto db = detox.getBoundingBox(0, -1, true);
        const float x = sq.getRight() + h * 0.3f;
        const float dy = sq.getCentreY() - sb.getCentreY();  // centre the caps on the icon
        sound.moveRangeOfGlyphs(0, -1, x - sb.getX(), dy);
        detox.moveRangeOfGlyphs(0, -1, x + sb.getWidth() + h * 0.22f - db.getX(), dy);

        g.setColour(titleColour(isDark));
        sound.draw(g);
        g.setColour(subtitleColour(isDark));
        detox.draw(g);
        return inlineWidthForHeight(h);
    }

    float inlineWidthForHeight(float h) const
    {
        auto [sound, detox] = inlineText(h);
        return h * 1.3f + sound.getBoundingBox(0, -1, true).getWidth() + h * 0.22f
               + detox.getBoundingBox(0, -1, true).getWidth();
    }

private:
    static juce::Colour titleColour(bool isDark) { return juce::Colour(isDark ? 0xfff1f5ff : 0xff090d17); }
    static juce::Colour subtitleColour(bool isDark) { return juce::Colour(isDark ? 0xffa0a3ad : 0xff2b3a53); }

    // One line of text at baseline 0 with extra letter spacing (in em), keeping pair kerning.
    static juce::GlyphArrangement text(const juce::String& s, const juce::Typeface::Ptr& face, float em, float tracking)
    {
        juce::GlyphArrangement ga;
        const juce::Font font(juce::FontOptions(face).withPointHeight(em));
        ga.addLineOfText(font, s, 0.0f, 0.0f);
        for (int i = 1; i < ga.getNumGlyphs(); ++i)
            ga.moveRangeOfGlyphs(i, 1, tracking * em * (float) i, 0.0f);
        return ga;
    }

    float lockupWidth(float u) const
    {
        const auto [title, sub] = lockupText(u);
        const float tw = title.getBoundingBox(0, -1, true).getWidth();
        const float sw = sub.getBoundingBox(0, -1, true).getWidth();
        return 200.0f * u + 44.0f * u + juce::jmax(tw, sw);
    }

    std::pair<juce::GlyphArrangement, juce::GlyphArrangement> lockupText(float u) const
    {
        return { text("SOUND DETOX", extraBold, 80.0f * u, -0.04f),
                 text("BY LIL GRASS BLOCK", medium, 30.0f * u, 0.18f) };
    }

    std::pair<juce::GlyphArrangement, juce::GlyphArrangement> inlineText(float h) const
    {
        const float em = h * 0.56f;
        return { text("SOUND", extraBold, em, -0.02f), text("DETOX", medium, em, 0.06f) };
    }

    juce::Typeface::Ptr extraBold, medium;

    JUCE_DECLARE_NON_COPYABLE(Logo)
};
} // namespace sf
