#pragma once

#include <juce_core/juce_core.h>

namespace sd
{
struct LibraryFileCounts
{
    int samples = 0;
    int presets = 0;
};

inline LibraryFileCounts scanLibraryFolder(const juce::File& folder, bool presenceOnly = false)
{
    LibraryFileCounts counts;
    // Keep candidate extensions in sync with src/indexer.py.
    for (const auto& entry : juce::RangedDirectoryIterator(folder, true, "*", juce::File::findFiles,
                                                         juce::File::FollowSymlinks::no))
    {
        const auto& file = entry.getFile();
        if (file.hasFileExtension(".wav;.flac;.aif;.aiff;.aifc;.mp3"))
            ++counts.samples;
        else if (file.hasFileExtension(".serumpreset;.fxp"))
            ++counts.presets;
        if (presenceOnly && counts.samples > 0 && counts.presets > 0)
            break;
    }
    return counts;
}
}
