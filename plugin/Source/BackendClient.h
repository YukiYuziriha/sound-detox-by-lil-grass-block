#pragma once

#include <JuceHeader.h>

struct BackendDiscovery
{
    juce::String baseUrl { "http://127.0.0.1:8765" };
    juce::String projectRoot;
    juce::String pythonExe;
    juce::String pythonwExe;
    juce::String serverScript;
    juce::String pythonArch;  // macOS: "arm64" / "x86_64", the arch the venv's wheels were installed for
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
    juce::String previewWavPath;  // the register closest to the query (double-click plays this one)
    juce::String previewMidPath;  // C4 preview (high register button)
    juce::String previewLowPath;  // C2 preview (low register button); empty for presets indexed without one
    bool recommendedLow { false };  // the backend picked the low register for this query
    juce::String alsoInText;
    int duplicateCount { 0 };
};

struct BackendStatus
{
    enum class State
    {
        Online,    // answering /health
        Starting,  // a backend process is launching / loading, or an automatic retry is pending
        Error      // not running and automatic restarts are used up: the user has to press Restart
    };

    State state { State::Error };
    juce::String reason;   // short: the startup stage while Starting, the cause on Error
    juce::String detail;   // longer explanation for the tooltip
    int elapsedSec { 0 };  // Starting: seconds since the process was launched
    bool retrying { false };  // Starting: waiting to relaunch after a failure; reason is the failure
    juce::var health;      // Online: the /health body
};

class BackendClient
{
public:
    BackendClient();

    BackendDiscovery loadDiscovery() const;
    juce::String getBaseUrl() const;

    bool checkHealth(juce::var& outJson) const;

    // Health check plus supervision. A dead backend is relaunched automatically a few times
    // (with back-off); a live one, however slow, is never touched. Safe from any thread.
    BackendStatus pollStatus();
    // Blocks until the backend is online (true) or has failed (false). For request threads.
    bool ensureBackendStarted();
    // Kills the backend this machine is running (ours or another plugin instance's) and launches
    // a fresh one, resetting the automatic-restart budget. Blocks for up to a few seconds.
    void forceRestart();

    static juce::File getAppDataDir();
    static juce::File getLogFile();

    bool getConfig(juce::var& outJson) const;
    bool detectPaths(juce::var& outJson) const;
    bool saveConfig(const juce::var& configJson, juce::String& outError) const;

    bool searchAudioFile(const juce::File& audioFile,
                         int topK,
                         const juce::String& synthFilter,
                         bool excludeArps,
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
    // Callers hold the supervisor mutex (BackendClient.cpp).
    BackendStatus evaluateOfflineLocked(bool allowAutoStart);
    bool launchServerLocked();

    // Both return false for an unreachable backend or an HTTP error status; outJson still
    // holds the parsed body (e.g. {"detail": ...}) when there was one.
    bool httpGetJson(const juce::String& endpoint, juce::var& outJson, int timeoutMs = 4000) const;
    bool httpPostJson(const juce::String& endpoint, const juce::var& body, juce::var& outJson, int timeoutMs = 8000) const;
};
