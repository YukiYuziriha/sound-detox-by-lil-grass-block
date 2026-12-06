#pragma once

#include <juce_core/juce_core.h>
#include <map>

namespace sd
{
inline juce::File referenceTakesDirectory()
{
    auto appData = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
#if JUCE_MAC
    appData = appData.getChildFile("Application Support");
#endif
    return appData.getChildFile("SerumFinder/Reference Takes");
}

struct LibraryFileCounts
{
    int samples = 0;
    int presets = 0;
};

// Keep folder classification in sync with src/library_scan.py.
class LibraryFolderPolicy
{
public:
    struct State
    {
        bool serumRoot = false;
        bool inPresets = false;
        bool sampleAsset = false;
        bool metadata = false;
        bool inSerum = false;
    };

    explicit LibraryFolderPolicy(const juce::File& rootFolder) : root(rootFolder) {}

    State state(const juce::File& folder)
    {
        const auto key = folder.getFullPathName();
        if (const auto it = states.find(key); it != states.end())
            return it->second;

        const auto parent = folder == root ? State{} : state(folder.getParentDirectory());
        const auto name = folder.getFileName().toLowerCase();
        State result;
        result.metadata = parent.metadata || name == "__macosx" || (parent.inSerum && name == "macosx");
        result.serumRoot = !parent.inSerum && !result.metadata && isSerumRoot(folder);
        result.inSerum = parent.inSerum || result.serumRoot;
        result.inPresets = parent.inPresets || (parent.serumRoot && name == "presets");
        result.sampleAsset = parent.sampleAsset || (parent.serumRoot &&
            (name == "tables" || name == "impulses" || name == "multisamples" || name == "noises")) ||
            (parent.inPresets && isPresetPackAsset(name));
        states.emplace(key, result);
        return result;
    }

private:
    static bool isSerumRoot(const juce::File& folder)
    {
        bool presets = false, tables = false, assets = false;
        for (const auto& entry : juce::RangedDirectoryIterator(folder, false, "*", juce::File::findDirectories,
                                                              juce::File::FollowSymlinks::yes))
        {
            const auto name = entry.getFile().getFileName().toLowerCase();
            presets |= name == "presets";
            tables |= name == "tables";
            assets |= name == "impulses" || name == "multisamples" || name == "noises";
            if (presets && tables && assets)
                return true;
        }
        return false;
    }

    static bool isPresetPackAsset(const juce::String& name)
    {
        juce::String words = " ";
        for (const auto c : name)
        {
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
                words += juce::String::charToString(c);
            else if (!words.endsWithChar(' '))
                words += " ";
        }
        if (!words.endsWithChar(' '))
            words += " ";
        if (words.contains(" noise osc "))
            return true;
        if (words.contains(" presets ") || words.contains(" samples ") ||
            words.contains(" loops ") || words.contains(" one shots "))
            return false;
        return words.contains(" wavetable ") || words.contains(" wavetables ") || words.contains(" single cycle ");
    }

    juce::File root;
    std::map<juce::String, State> states;
};

inline LibraryFileCounts scanLibraryFolder(const juce::File& folder, bool presenceOnly = false)
{
    LibraryFileCounts counts;
    LibraryFolderPolicy policy(folder);
    const auto takes = referenceTakesDirectory();
    // Keep candidate extensions in sync with src/indexer.py.
    for (const auto& entry : juce::RangedDirectoryIterator(folder, true, "*", juce::File::findFiles,
                                                         juce::File::FollowSymlinks::no))
    {
        const auto& file = entry.getFile();
        const bool audio = file.hasFileExtension(".wav;.flac;.aif;.aiff;.aifc;.mp3");
        const bool preset = file.hasFileExtension(".serumpreset;.fxp");
        if (!audio && !preset)
            continue;
        if (file.isAChildOf(takes))
            continue;
        const auto state = policy.state(file.getParentDirectory());
        if (state.metadata)
            continue;
        if (audio && !state.sampleAsset)
            ++counts.samples;
        else if (preset)
            ++counts.presets;
        if (presenceOnly && counts.samples > 0 && counts.presets > 0)
            break;
    }
    return counts;
}
}
