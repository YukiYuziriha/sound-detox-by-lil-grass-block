#pragma once

// Serum Finder logo, shared by the plugin and SerumFinderSetup.exe.
// Geometry follows plugin/Resources/logo-mark.svg (a 120x120 magnifier with a waveform);
// plugin/Resources/make_icons.py draws the same thing for the PNG / ICO files.
//
// Hold it as juce::SharedResourcePointer<sf::Logo>: it owns the embedded Unbounded typefaces,
// and the shared pointer frees them with the last window instead of at DLL unload.

#include <JuceHeader.h>
#include <SFBinaryData.h>
#include "SFTheme.h"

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
        const float s = size / 120.0f;
        const auto t = juce::AffineTransform::scale(s).translated(bounds.getCentreX() - size * 0.5f,
                                                                  bounds.getCentreY() - size * 0.5f);
        const juce::PathStrokeType::JointStyle round = juce::PathStrokeType::curved;
        const auto cap = juce::PathStrokeType::rounded;

        juce::Path ring;
        ring.addEllipse(14.0f, 14.0f, 72.0f, 72.0f);  // circle cx=50 cy=50 r=36
        g.setColour(brand::lime);
        g.strokePath(ring, juce::PathStrokeType(10.0f * s), t);

        juce::Path handle;
        handle.startNewSubPath(77.0f, 77.0f);
        handle.lineTo(106.0f, 106.0f);
        g.strokePath(handle, juce::PathStrokeType(14.0f * s, round, cap), t);

        // M26 50 C31 30, 37 30, 42 50 S53 70, 58 50 S67 36, 74 50 (S = reflected control point)
        juce::Path wave;
        wave.startNewSubPath(26.0f, 50.0f);
        wave.cubicTo(31.0f, 30.0f, 37.0f, 30.0f, 42.0f, 50.0f);
        wave.cubicTo(47.0f, 70.0f, 53.0f, 70.0f, 58.0f, 50.0f);
        wave.cubicTo(63.0f, 30.0f, 67.0f, 36.0f, 74.0f, 50.0f);
        g.setColour(brand::wave);
        g.strokePath(wave, juce::PathStrokeType(5.0f * s, round, cap), t);
    }

    // App icon: the mark on a dark rounded square (design: side 360, radius 84, mark 260).
    static void drawAppIcon(juce::Graphics& g, juce::Rectangle<float> bounds)
    {
        const float side = juce::jmin(bounds.getWidth(), bounds.getHeight());
        const auto sq = bounds.withSizeKeepingCentre(side, side);
        g.setColour(brand::plate);
        g.fillRoundedRectangle(sq, side * 84.0f / 360.0f);
        drawMark(g, sq.withSizeKeepingCentre(side * 260.0f / 360.0f, side * 260.0f / 360.0f));
    }

    // Horizontal lockup: icon plate + "SERUM" / "PRESET FINDER", left-aligned and vertically
    // centred in `bounds`; shrinks to fit the width. Returns the width it used.
    // Design units (plate = 200): plate radius 48, mark 148, gap 44, SERUM 112 (tracking -0.04em),
    // PRESET FINDER 30 (tracking 0.5em), 10 between the lines.
    float drawLockup(juce::Graphics& g, juce::Rectangle<float> bounds, bool isDark) const
    {
        float u = bounds.getHeight() / 200.0f;
        const float natural = lockupWidth(u);
        if (natural > bounds.getWidth())
            u *= bounds.getWidth() / natural;

        const float plate = 200.0f * u;
        const auto sq = juce::Rectangle<float>(bounds.getX(), bounds.getCentreY() - plate * 0.5f, plate, plate);
        g.setColour(brand::plate);
        g.fillRoundedRectangle(sq, 48.0f * u);
        drawMark(g, sq.withSizeKeepingCentre(148.0f * u, 148.0f * u));

        auto title = text("SERUM", extraBold, 112.0f * u, -0.04f);
        auto sub = text("PRESET FINDER", medium, 30.0f * u, 0.5f);
        const auto tb = title.getBoundingBox(0, -1, true);
        const auto sb = sub.getBoundingBox(0, -1, true);
        const float gap = 10.0f * u;
        const float top = sq.getCentreY() - (tb.getHeight() + gap + sb.getHeight()) * 0.5f;
        const float x = sq.getRight() + 44.0f * u;
        title.moveRangeOfGlyphs(0, -1, x - tb.getX(), top - tb.getY());
        sub.moveRangeOfGlyphs(0, -1, x - sb.getX(), top + tb.getHeight() + gap - sb.getY());

        g.setColour(isDark ? brand::titleOnDark : brand::titleOnLight);
        title.draw(g);
        g.setColour(isDark ? brand::subtitleOnDark : brand::subtitleOnLight);
        sub.draw(g);
        return lockupWidth(u);
    }

    float lockupWidthForHeight(float height) const { return lockupWidth(height / 200.0f); }

    // Compact one-line logo for short headers: icon plate + "SERUM FINDER", the icon filling the
    // height of `bounds`. Returns the width it used.
    float drawInline(juce::Graphics& g, juce::Rectangle<float> bounds, bool isDark) const
    {
        const float h = bounds.getHeight();
        const auto sq = juce::Rectangle<float>(bounds.getX(), bounds.getY(), h, h);
        g.setColour(brand::plate);
        g.fillRoundedRectangle(sq, h * 0.24f);
        drawMark(g, sq.withSizeKeepingCentre(h * 0.74f, h * 0.74f));

        auto [serum, finder] = inlineText(h);
        const auto sb = serum.getBoundingBox(0, -1, true);
        const auto fb = finder.getBoundingBox(0, -1, true);
        const float x = sq.getRight() + h * 0.3f;
        const float dy = sq.getCentreY() - sb.getCentreY();  // centre the caps on the icon
        serum.moveRangeOfGlyphs(0, -1, x - sb.getX(), dy);
        finder.moveRangeOfGlyphs(0, -1, x + sb.getWidth() + h * 0.22f - fb.getX(), dy);

        g.setColour(isDark ? brand::titleOnDark : brand::titleOnLight);
        serum.draw(g);
        g.setColour(isDark ? brand::subtitleOnDark : brand::subtitleOnLight);
        finder.draw(g);
        return inlineWidthForHeight(h);
    }

    float inlineWidthForHeight(float h) const
    {
        auto [serum, finder] = inlineText(h);
        return h * 1.3f + serum.getBoundingBox(0, -1, true).getWidth() + h * 0.22f
               + finder.getBoundingBox(0, -1, true).getWidth();
    }

private:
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
        const float tw = text("SERUM", extraBold, 112.0f * u, -0.04f).getBoundingBox(0, -1, true).getWidth();
        const float sw = text("PRESET FINDER", medium, 30.0f * u, 0.5f).getBoundingBox(0, -1, true).getWidth();
        return 200.0f * u + 44.0f * u + juce::jmax(tw, sw);
    }

    std::pair<juce::GlyphArrangement, juce::GlyphArrangement> inlineText(float h) const
    {
        const float em = h * 0.56f;
        return { text("SERUM", extraBold, em, -0.02f), text("FINDER", medium, em, 0.06f) };
    }

    juce::Typeface::Ptr extraBold, medium;

    JUCE_DECLARE_NON_COPYABLE(Logo)
};
} // namespace sf
