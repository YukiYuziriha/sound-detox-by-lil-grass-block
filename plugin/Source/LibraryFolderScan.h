#pragma once

#include <JuceHeader.h>

namespace sf
{
inline bool isSupportedAudioFile(const juce::File& file)
{
    const auto ext = file.getFileExtension().toLowerCase();
    return ext == ".wav" || ext == ".mp3" || ext == ".flac" || ext == ".aif" || ext == ".aiff" || ext == ".ogg";
}

struct LibraryFolderCounts
{
    int serum1 { 0 }, serum2 { 0 }, samples { 0 };
    int presets() const { return serum1 + serum2; }
};

inline LibraryFolderCounts scanLibraryFolder(const juce::File& folder, bool scanPresets = true, bool scanSamples = true)
{
    LibraryFolderCounts counts;
    for (const auto& entry : juce::RangedDirectoryIterator(folder, true, "*", juce::File::findFiles,
                                                          juce::File::FollowSymlinks::no))
    {
        const auto& file = entry.getFile();
        if (scanPresets && file.hasFileExtension("fxp"))
            ++counts.serum1;
        else if (scanPresets && file.hasFileExtension("SerumPreset"))
            ++counts.serum2;
        // Ogg is supported as a query input, but not indexed as a library sample.
        else if (scanSamples && isSupportedAudioFile(file) && !file.hasFileExtension("ogg"))
            ++counts.samples;
    }
    return counts;
}
} // namespace sf
