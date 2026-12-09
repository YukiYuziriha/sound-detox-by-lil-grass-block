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

struct SearchRequest
{
    juce::File file;
    int topK { 7 };
    bool includeSamples { true };
    bool includePresets { true };
    bool excludeArps { true };
    bool deepMatch { false };
    double startSec { -1.0 };
    double endSec { -1.0 };
    juce::String rangeLabel;

    bool hasRegion() const { return endSec > startSec && startSec >= 0.0; }
};

struct SearchMatch
{
    int rank { 0 };
    juce::String presetName;
    juce::String source { "preset" };
    juce::String libraryName;
    juce::String extension;
    double scorePct { 0.0 };
    double cosine { 0.0 };
    juce::String path;
    juce::String previewPath;
    juce::String alsoInText;
    int duplicateCount { 0 };
    int rating { 0 };

    bool isSample() const { return source == "sample"; }
    const juce::String& auditionPath() const { return isSample() ? path : previewPath; }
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

    bool searchAudioFile(const SearchRequest& request,
                         juce::Array<SearchMatch>& outMatches,
                         int& outIndexedTotal,
                         juce::String& outError) const;

    bool saveSearchFeedback(const SearchRequest& request, const SearchMatch& match,
                            int rating, juce::String& outError) const;

    bool startIndexing(bool retryFailed, juce::String& outError) const;
    bool stopIndexing(juce::String& outError) const;
    bool getIndexStatus(juce::var& outJson) const;
    bool revealFile(const juce::String& path) const;

private:
    // Both return false for an unreachable backend or an HTTP error status; outJson still
    // holds the parsed body (e.g. {"detail": ...}) when there was one.
    bool httpGetJson(const juce::String& endpoint, juce::var& outJson, int timeoutMs = 4000) const;
    bool httpPostJson(const juce::String& endpoint, const juce::var& body, juce::var& outJson, int timeoutMs = 8000) const;
};
