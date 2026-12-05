#pragma once

#include <JuceHeader.h>

namespace sf
{
#if JUCE_WINDOWS || JUCE_MAC
inline constexpr bool supportsResultTrash = true;
#else
inline constexpr bool supportsResultTrash = false;
#endif
juce::String moveOriginalToTrash(const juce::File& file); // Worker thread; empty on success.
}
