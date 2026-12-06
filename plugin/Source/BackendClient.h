#pragma once

#include <JuceHeader.h>

struct BackendDiscovery
{
    juce::String baseUrl { "http://127.0.0.1:8765" };
    juce::String projectRoot;
    juce::String pythonExe;
    juce::String pythonwExe;
    juce::String serverScript;
};

struct SearchMatch
{
    int rank { 0 };
    juce::String presetName;
    juce::String synth;
    juce::String libraryName;
    juce::String extension;
    double scorePct { 0.0 };
    double cosine { 0.0 };
    juce::String presetPath;
    juce::String previewWavPath;
    juce::String alsoInText;
    int duplicateCount { 0 };
    bool isSample { false };

    const juce::String& auditionPath() const { return isSample ? presetPath : previewWavPath; }
};

class BackendClient
{
public:
    BackendClient();

    BackendDiscovery loadDiscovery() const;
    juce::String getBaseUrl() const;

    bool checkHealth(juce::var& outJson) const;
    bool ensureBackendStarted();

    bool getConfig(juce::var& outJson) const;
    bool detectPaths(juce::var& outJson) const;
    bool saveConfig(const juce::var& configJson, juce::String& outError) const;

    bool searchAudioFile(const juce::File& audioFile,
                         int topK,
                         const juce::String& synthFilter,
                         bool excludeArps,
                         bool includeSamples,
                         bool includePresets,
                         double startSec,
                         double endSec,
                         juce::Array<SearchMatch>& outMatches,
                         int& outIndexedTotal,
                         juce::String& outError) const;

    bool startIndexing(bool retryFailed, juce::String& outError) const;
    bool stopIndexing(juce::String& outError) const;
    bool getIndexStatus(juce::var& outJson) const;
    bool revealFile(const juce::String& path) const;

private:
    bool checkSampleCapability(bool& supported, juce::String& outError) const;

    // Both return false for an unreachable backend or an HTTP error status; outJson still
    // holds the parsed body (e.g. {"detail": ...}) when there was one.
    bool httpGetJson(const juce::String& endpoint, juce::var& outJson, int timeoutMs = 4000) const;
    bool httpPostJson(const juce::String& endpoint, const juce::var& body, juce::var& outJson, int timeoutMs = 8000) const;
};
