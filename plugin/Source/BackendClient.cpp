#include "BackendClient.h"

#include <mutex>

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #include <windows.h>
#else
 #include <cerrno>
 #include <signal.h>
 #if JUCE_MAC
  #include <libproc.h>
 #endif
#endif

namespace
{
constexpr int kMaxAutoStarts = 3;                // automatic launches before we ask the user
constexpr int kAutoStartBackoffMs[] = { 0, 3000, 10000 };
constexpr double kStartupTimeoutSec = 300.0;     // a cold first start on macOS can take minutes
constexpr juce::int64 kNotRespondingMs = 30000;  // process up but /health silent this long

// The backend server is one per machine, so its process handle and the supervision state are
// shared by every plugin instance and every background thread in this DAW process.
struct Supervisor
{
    std::mutex mutex;  // guards everything below
    std::unique_ptr<juce::ChildProcess> proc;
    int autoStarts { 0 };
    juce::int64 lastSpawnMs { 0 };
    juce::String spawnError;        // short cause when we could not even launch the process
    juce::String spawnErrorDetail;
    bool spawnErrorFatal { false };  // retrying cannot help (not installed): skip auto-restarts
    juce::int64 notRespondingSinceMs { 0 };
};

Supervisor& supervisor()
{
    static Supervisor s;
    return s;
}

juce::int64 nowMs() { return juce::Time::currentTimeMillis(); }

// Written by server.py while it starts (see _write_startup_status) and by us right before launch.
struct StartupInfo
{
    bool exists { false };
    int pid { 0 };
    juce::String stage;
    juce::String error;
    double startedSec { 0.0 };
    double updatedSec { 0.0 };
};

juce::File startupFile() { return BackendClient::getAppDataDir().getChildFile("startup.json"); }

StartupInfo readStartupInfo()
{
    StartupInfo info;
    auto f = startupFile();
    if (!f.existsAsFile())
        return info;
    auto parsed = juce::JSON::parse(f.loadFileAsString());
    if (auto* obj = parsed.getDynamicObject())
    {
        info.exists = true;
        info.pid = static_cast<int>(obj->getProperty("pid"));
        info.stage = obj->getProperty("stage").toString();
        info.error = obj->getProperty("error").toString();
        info.startedSec = static_cast<double>(obj->getProperty("started"));
        info.updatedSec = static_cast<double>(obj->getProperty("updated"));
    }
    return info;
}

void writeLaunchMarker()
{
    // Lets other DAW processes see a launch in progress before Python has written anything.
    const double now = static_cast<double>(nowMs()) / 1000.0;
    auto* obj = new juce::DynamicObject();
    obj->setProperty("pid", 0);
    obj->setProperty("stage", "launching");
    obj->setProperty("error", "");
    obj->setProperty("started", now);
    obj->setProperty("updated", now);
    auto f = startupFile();
    f.getParentDirectory().createDirectory();
    f.replaceWithText(juce::JSON::toString(juce::var(obj), true));
}

juce::String stageLabel(const juce::String& stage)
{
    if (stage == "launching") return "launching Python";
    if (stage == "importing") return "loading libraries";
    if (stage == "loading")   return "loading index";
    if (stage == "binding")   return "opening port";
    if (stage == "ready")     return "connecting";
    return stage.isNotEmpty() ? stage : "launching Python";
}

// True only for a live process that looks like our Python backend, so a recycled PID that
// now belongs to some other program is never reported alive (and never killed).
bool isBackendPidAlive(int pid, bool requirePythonImage = false)
{
    if (pid <= 0)
        return false;
#if JUCE_WINDOWS
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (h == nullptr)
        return false;
    DWORD code = 0;
    bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    if (alive)
    {
        wchar_t buf[1024] = {};
        DWORD len = static_cast<DWORD>(std::size(buf));
        if (QueryFullProcessImageNameW(h, 0, buf, &len))
            alive = juce::String(buf).toLowerCase().contains("python");
        else
            alive = !requirePythonImage;
    }
    CloseHandle(h);
    return alive;
#else
    if (::kill(static_cast<pid_t>(pid), 0) != 0)
        return false;  // gone, or not ours (EPERM)
   #if JUCE_MAC
    char path[PROC_PIDPATHINFO_MAXSIZE] = {};
    if (proc_pidpath(pid, path, sizeof(path)) <= 0)
        return !requirePythonImage;  // exists but unreadable (sandboxed host, e.g. AU in Logic)
    return juce::String(path).toLowerCase().contains("python");
   #else
    return !requirePythonImage;
   #endif
#endif
}

void killBackendPid(int pid)
{
    // Only ever kill a process we can positively identify as Python.
    if (!isBackendPidAlive(pid, true))
        return;
#if JUCE_WINDOWS
    if (HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, static_cast<DWORD>(pid)))
    {
        TerminateProcess(h, 1);
        WaitForSingleObject(h, 3000);
        CloseHandle(h);
    }
#else
    ::kill(static_cast<pid_t>(pid), SIGTERM);
    for (int i = 0; i < 20 && isBackendPidAlive(pid); ++i)
        juce::Thread::sleep(100);
    if (isBackendPidAlive(pid))
        ::kill(static_cast<pid_t>(pid), SIGKILL);
#endif
}

juce::String formatLogHint()
{
    return "Log: " + BackendClient::getLogFile().getFullPathName() + "\nClick the message to show the log file.";
}

juce::String detailFrom(const juce::var& resp, const juce::String& fallback)
{
    if (auto* obj = resp.getDynamicObject())
    {
        auto d = obj->getProperty("detail").toString();
        if (d.isEmpty())
            d = obj->getProperty("message").toString();
        if (d.isNotEmpty())
            return d;
    }
    return fallback;
}
} // namespace

BackendClient::BackendClient() = default;

juce::File BackendClient::getAppDataDir()
{
    auto appData = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
#if JUCE_MAC
    appData = appData.getChildFile("Application Support");
#endif
    return appData.getChildFile("SerumFinder");
}

juce::File BackendClient::getLogFile()
{
    return getAppDataDir().getChildFile("server.log");
}

BackendDiscovery BackendClient::loadDiscovery() const
{
    BackendDiscovery info;
    auto discoveryFile = getAppDataDir().getChildFile("backend.json");

    if (discoveryFile.existsAsFile())
    {
        auto parsed = juce::JSON::parse(discoveryFile);
        if (auto* obj = parsed.getDynamicObject())
        {
            auto host = obj->getProperty("host").toString();
            int port = static_cast<int>(obj->getProperty("port"));
            if (host.isNotEmpty() && port > 0)
                info.baseUrl = "http://" + host + ":" + juce::String(port);
            info.projectRoot = obj->getProperty("project_root").toString();
            info.pythonExe = obj->getProperty("python_exe").toString();
            info.pythonwExe = obj->getProperty("pythonw_exe").toString();
            info.serverScript = obj->getProperty("server_script").toString();
        }
    }
    return info;
}

juce::String BackendClient::getBaseUrl() const
{
    return loadDiscovery().baseUrl;
}

bool BackendClient::httpGetJson(const juce::String& endpoint, juce::var& outJson, int timeoutMs) const
{
    juce::URL url(getBaseUrl() + endpoint);
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inAddress)
                       .withHttpRequestCmd("GET")
                       .withConnectionTimeoutMs(timeoutMs)
                       .withStatusCode(&statusCode);

    if (auto stream = url.createInputStream(options))
    {
        auto text = stream->readEntireStreamAsString();
        outJson = juce::JSON::parse(text);
        return statusCode < 400 && !outJson.isVoid();
    }
    return false;
}

bool BackendClient::httpPostJson(const juce::String& endpoint, const juce::var& body, juce::var& outJson, int timeoutMs) const
{
    auto jsonText = juce::JSON::toString(body, true);
    juce::URL url = juce::URL(getBaseUrl() + endpoint).withPOSTData(jsonText);
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders("Content-Type: application/json\r\n")
                       .withHttpRequestCmd("POST")
                       .withConnectionTimeoutMs(timeoutMs)
                       .withStatusCode(&statusCode);

    if (auto stream = url.createInputStream(options))
    {
        auto text = stream->readEntireStreamAsString();
        outJson = juce::JSON::parse(text);
        return statusCode < 400 && !outJson.isVoid();
    }
    return false;
}

bool BackendClient::checkHealth(juce::var& outJson) const
{
    return httpGetJson("/health", outJson, 1500);
}

BackendStatus BackendClient::pollStatus()
{
    BackendStatus st;
    auto& sv = supervisor();
    if (checkHealth(st.health))
    {
        std::lock_guard<std::mutex> lock(sv.mutex);
        sv.autoStarts = 0;
        sv.spawnError.clear();
        sv.spawnErrorFatal = false;
        sv.notRespondingSinceMs = 0;
        st.state = BackendStatus::State::Online;
        return st;
    }
    std::lock_guard<std::mutex> lock(sv.mutex);
    return evaluateOfflineLocked(true);
}

BackendStatus BackendClient::evaluateOfflineLocked(bool allowAutoStart)
{
    using State = BackendStatus::State;
    auto& sv = supervisor();
    BackendStatus st;
    const auto now = nowMs();
    const double nowSec = static_cast<double>(now) / 1000.0;
    const auto info = readStartupInfo();
    const bool ourAlive = sv.proc != nullptr && sv.proc->isRunning();
    const bool pidAlive = isBackendPidAlive(info.pid);
    // A fresh launch marker means some plugin is launching Python right now, unless the marker
    // is our own and our process is already dead (Python failed before writing anything).
    const bool ourMarker = sv.lastSpawnMs > 0
                           && std::abs(info.updatedSec * 1000.0 - static_cast<double>(sv.lastSpawnMs)) < 5000.0;
    const bool launchInProgress = info.stage == "launching" && nowSec - info.updatedSec < 60.0
                                  && (ourAlive || !ourMarker);

    if ((ourAlive || pidAlive || launchInProgress) && info.stage != "error")
    {
        // A backend process exists: wait for it, never start a second one.
        if (info.stage == "ready" && pidAlive)
        {
            // Loaded and listening, but /health timed out: busy (e.g. heavy indexing) or hung.
            if (sv.notRespondingSinceMs == 0)
                sv.notRespondingSinceMs = now;
            if (now - sv.notRespondingSinceMs > kNotRespondingMs)
            {
                st.state = State::Error;
                st.reason = "not responding";
                st.detail = "The backend process is running but has not answered for over 30 s.\n"
                            "Press Restart to kill it and start a fresh one.\n" + formatLogHint();
                return st;
            }
        }
        else
        {
            sv.notRespondingSinceMs = 0;
        }

        double startedSec = info.startedSec > 0.0 ? info.startedSec : nowSec;
        if (ourAlive && sv.lastSpawnMs > 0)
            startedSec = static_cast<double>(sv.lastSpawnMs) / 1000.0;
        st.elapsedSec = juce::jmax(0, static_cast<int>(nowSec - startedSec));

        if (info.stage != "ready" && st.elapsedSec > kStartupTimeoutSec)
        {
            st.state = State::Error;
            st.reason = "startup timed out";
            st.detail = "The backend has been starting for over " + juce::String(static_cast<int>(kStartupTimeoutSec / 60))
                        + " minutes (stuck while " + stageLabel(info.stage) + ").\n"
                        + "Press Restart to try again.\n" + formatLogHint();
            return st;
        }
        st.state = State::Starting;
        st.reason = stageLabel(info.stage);
        st.detail = "The backend is starting (" + st.reason + "). The first start after installing can take a few minutes.";
        return st;
    }

    // Nothing is running. Work out why, for the message.
    sv.notRespondingSinceMs = 0;
    juce::String reason, detail;
    if (sv.spawnError.isNotEmpty())
    {
        reason = sv.spawnError;
        detail = sv.spawnErrorDetail;
    }
    else if (info.stage == "error" && info.error.isNotEmpty())
    {
        reason = info.error;
        detail = "The backend stopped during startup: " + info.error + "\n" + formatLogHint();
    }
    else if (sv.proc != nullptr)
    {
        const auto code = sv.proc->getExitCode();
        const bool duringStartup = info.stage.isNotEmpty() && info.stage != "ready";
        reason = duringStartup ? "crashed while " + stageLabel(info.stage)
                               : "backend exited (code " + juce::String(static_cast<int>(code)) + ")";
        detail = "The backend process exited with code " + juce::String(static_cast<int>(code)) + ".\n" + formatLogHint();
    }
    else
    {
        reason = "backend not running";
        detail = "The backend is not running.\n" + formatLogHint();
    }

    if (allowAutoStart && !sv.spawnErrorFatal && sv.autoStarts < kMaxAutoStarts)
    {
        if (now - sv.lastSpawnMs >= kAutoStartBackoffMs[sv.autoStarts])
        {
            ++sv.autoStarts;
            if (launchServerLocked())
            {
                st.state = State::Starting;
                st.reason = stageLabel("launching");
                st.detail = "Starting the backend.";
                return st;
            }
            if (!sv.spawnErrorFatal && sv.autoStarts < kMaxAutoStarts)
            {
                st.state = State::Starting;
                st.retrying = true;
                st.reason = sv.spawnError;
                st.detail = sv.spawnErrorDetail;
                return st;
            }
            st.state = State::Error;
            st.reason = sv.spawnError;
            st.detail = sv.spawnErrorDetail;
            return st;
        }
        // Waiting out the back-off before the next automatic attempt
        st.state = State::Starting;
        st.retrying = true;
        st.reason = reason;
        st.detail = "Last attempt failed (" + reason + "). Retrying automatically.\n" + detail;
        return st;
    }

    st.state = State::Error;
    st.reason = reason;
    st.detail = detail;
    return st;
}

bool BackendClient::launchServerLocked()
{
    auto& sv = supervisor();
    sv.spawnError.clear();
    sv.spawnErrorDetail.clear();
    sv.spawnErrorFatal = false;

    auto fail = [&sv](const juce::String& reason, const juce::String& detail, bool fatal) {
        sv.spawnError = reason;
        sv.spawnErrorDetail = detail;
        sv.spawnErrorFatal = fatal;
        return false;
    };

    const auto discoveryFile = getAppDataDir().getChildFile("backend.json");
    if (!discoveryFile.existsAsFile())
        return fail("backend not installed",
                    "Missing " + discoveryFile.getFullPathName() + ".\nRun the Serum Finder installer again.", true);

    auto disc = loadDiscovery();
    const juce::String exe = disc.pythonwExe.isNotEmpty() ? disc.pythonwExe : disc.pythonExe;
    if (exe.isEmpty() || !juce::File(exe).existsAsFile())
        return fail("Python not found",
                    "Python was not found at \"" + exe + "\".\nRun the Serum Finder installer again.", true);
    if (disc.serverScript.isEmpty() || !juce::File(disc.serverScript).existsAsFile())
        return fail("server.py not found",
                    "The backend script was not found at \"" + disc.serverScript + "\".\nRun the Serum Finder installer again.", true);

    // Serialise launches across bridged/separate DAW processes too.
    juce::InterProcessLock ipcLock("SerumFinderServerSpawn");
    struct ScopedIpcUnlock
    {
        juce::InterProcessLock& l;
        bool locked;
        ~ScopedIpcUnlock() { if (locked) l.exit(); }
    } ipcGuard { ipcLock, ipcLock.enter(5000) };

    // Another DAW process may have launched one while we waited for the lock.
    juce::var health;
    const auto info = readStartupInfo();
    if (checkHealth(health) || (isBackendPidAlive(info.pid) && info.stage != "error"))
        return true;

    startupFile().deleteFile();  // never show a previous run's error for this launch
    writeLaunchMarker();
    sv.lastSpawnMs = nowMs();

    juce::StringArray args { exe, "-X", "utf8", disc.serverScript, "--log-to-file" };
    sv.proc = std::make_unique<juce::ChildProcess>();
    if (!sv.proc->start(args, 0))
    {
        sv.proc.reset();
        startupFile().deleteFile();
        return fail("could not launch Python",
                    "Starting \"" + exe + "\" failed.\nCheck that your antivirus / Gatekeeper is not blocking it.", false);
    }
    return true;
}

bool BackendClient::ensureBackendStarted()
{
    // Bounded by wall-clock time; each pollStatus() costs at most one /health timeout.
    const auto deadline = nowMs() + static_cast<juce::int64>(kStartupTimeoutSec * 1000.0) + 10000;
    for (;;)
    {
        const auto st = pollStatus();
        if (st.state == BackendStatus::State::Online)
            return true;
        if (st.state == BackendStatus::State::Error || nowMs() > deadline)
            return false;
        juce::Thread::sleep(500);
    }
}

void BackendClient::forceRestart()
{
    auto& sv = supervisor();
    std::lock_guard<std::mutex> lock(sv.mutex);

    const auto info = readStartupInfo();
    if (sv.proc != nullptr && sv.proc->isRunning())
        sv.proc->kill();
    killBackendPid(info.pid);  // started by another plugin instance / DAW, or the real interpreter behind a venv launcher
    sv.proc.reset();
    juce::Thread::sleep(300);  // let the OS release the listening port

    startupFile().deleteFile();
    sv.autoStarts = 1;
    sv.notRespondingSinceMs = 0;
    launchServerLocked();
}

bool BackendClient::getConfig(juce::var& outJson) const
{
    return httpGetJson("/config", outJson, 3000);
}

bool BackendClient::detectPaths(juce::var& outJson) const
{
    return httpGetJson("/detect-paths", outJson, 3000);
}

bool BackendClient::saveConfig(const juce::var& configJson, juce::String& outError) const
{
    juce::var resp;
    if (!httpPostJson("/config", configJson, resp, 15000))
    {
        outError = detailFrom(resp, "Failed to reach backend /config endpoint.");
        return false;
    }
    return true;
}

bool BackendClient::searchAudioFile(const SearchRequest& request,
                                    juce::Array<SearchMatch>& outMatches,
                                    int& outIndexedTotal,
                                    juce::String& outError) const
{
    outMatches.clear();
    outIndexedTotal = 0;

    if (!request.file.existsAsFile())
    {
        outError = "Audio file does not exist.";
        return false;
    }

    auto* reqObj = new juce::DynamicObject();
    reqObj->setProperty("path", request.file.getFullPathName());
    reqObj->setProperty("top_k", request.topK);
    reqObj->setProperty("include_samples", request.includeSamples);
    reqObj->setProperty("include_presets", request.includePresets);
    reqObj->setProperty("exclude_arps", request.excludeArps);
    reqObj->setProperty("deep_match", request.deepMatch);
    if (request.hasRegion())
    {
        reqObj->setProperty("start_sec", request.startSec);
        reqObj->setProperty("end_sec", request.endSec);
    }

    auto jsonText = juce::JSON::toString(juce::var(reqObj), true);
    juce::URL url = juce::URL(getBaseUrl() + "/search-path").withPOSTData(jsonText);

    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders("Content-Type: application/json\r\n")
                       .withHttpRequestCmd("POST")
                       .withConnectionTimeoutMs(60000)
                       .withStatusCode(&statusCode);

    auto stream = url.createInputStream(options);
    if (stream == nullptr)
    {
        outError = "Backend search request failed (check if server is running).";
        return false;
    }

    auto text = stream->readEntireStreamAsString();
    auto parsed = juce::JSON::parse(text);
    auto* root = parsed.getDynamicObject();
    if (root == nullptr)
    {
        outError = "Invalid JSON response from backend /search (HTTP " + juce::String(statusCode) + ").";
        return false;
    }

    if (statusCode >= 400 || root->hasProperty("detail"))
    {
        outError = root->getProperty("detail").toString();
        if (outError.isEmpty())
            outError = "Search failed with HTTP " + juce::String(statusCode);
        return false;
    }

    outIndexedTotal = static_cast<int>(root->getProperty("indexed_total"));
    auto resultsVar = root->getProperty("results");
    if (auto* arr = resultsVar.getArray())
    {
        for (const auto& item : *arr)
        {
            if (auto* obj = item.getDynamicObject())
            {
                SearchMatch m;
                m.rank = static_cast<int>(obj->getProperty("rank"));
                m.presetName = obj->getProperty("preset_name").toString();
                if (obj->getProperty("source").toString() == "sample")
                    m.source = "sample";
                m.libraryName = obj->getProperty("library_name").toString();
                m.extension = obj->getProperty("extension").toString();
                m.scorePct = static_cast<double>(obj->getProperty("score_pct"));
                m.cosine = static_cast<double>(obj->getProperty("cosine"));
                const int rating = static_cast<int>(obj->getProperty("rating"));
                m.rating = rating == -1 || rating == 1 ? rating : 0;
                m.path = obj->getProperty("path").toString();
                m.previewPath = obj->getProperty("preview_path").toString();
                if (m.path.isEmpty())
                    m.path = obj->getProperty("preset_path").toString();
                if (m.previewPath.isEmpty())
                    m.previewPath = obj->getProperty("preview_wav_path").toString();
                if (m.presetName.isEmpty() && m.path.isNotEmpty())
                    m.presetName = juce::File(m.path).getFileNameWithoutExtension();
                if (obj->hasProperty("preview_root"))
                    m.previewRoot = juce::jlimit(0, 127, static_cast<int>(obj->getProperty("preview_root")));
                m.alsoInText = obj->getProperty("also_in_text").toString();
                if (auto* alsoArr = obj->getProperty("also_in").getArray())
                    m.duplicateCount = alsoArr->size();
                outMatches.add(m);
            }
        }
    }
    return true;
}

bool BackendClient::saveSearchFeedback(const SearchRequest& request, const SearchMatch& match,
                                       int rating, juce::String& outError) const
{
    auto* body = new juce::DynamicObject();
    body->setProperty("reference_path", request.file.getFullPathName());
    body->setProperty("start_sec", request.hasRegion() ? juce::var(request.startSec) : juce::var());
    body->setProperty("end_sec", request.hasRegion() ? juce::var(request.endSec) : juce::var());
    body->setProperty("result_path", match.path);
    body->setProperty("source", match.source);
    body->setProperty("rating", rating);

    juce::var response;
    if (httpPostJson("/search-feedback", juce::var(body), response)
        && static_cast<bool>(response.getProperty("ok", false)))
        return true;

    outError = detailFrom(response, "Could not save search feedback. Check that the backend is up to date.");
    return false;
}

bool BackendClient::startIndexing(bool retryFailed, juce::String& outError) const
{
    auto* obj = new juce::DynamicObject();
    obj->setProperty("retry_failed", retryFailed);
    juce::var resp;
    if (!httpPostJson("/index/start", juce::var(obj), resp, 5000))
    {
        outError = detailFrom(resp, "Failed to start indexing on backend.");
        return false;
    }
    if (auto* r = resp.getDynamicObject())
    {
        if (r->hasProperty("started") && !static_cast<bool>(r->getProperty("started")))
        {
            outError = detailFrom(resp, "Indexing did not start.");
            return false;
        }
    }
    return true;
}

bool BackendClient::stopIndexing(juce::String& outError) const
{
    juce::var resp;
    if (!httpPostJson("/index/stop", juce::var(new juce::DynamicObject()), resp, 5000))
    {
        outError = "Failed to stop indexing on backend.";
        return false;
    }
    return true;
}

bool BackendClient::getIndexStatus(juce::var& outJson) const
{
    return httpGetJson("/index/status", outJson, 3000);
}

bool BackendClient::presetPreview(const juce::String& presetPath, juce::String& outWav, juce::String& error) const
{
    auto* obj = new juce::DynamicObject();
    obj->setProperty("path", presetPath);
    juce::var resp;
    if (httpPostJson("/preset-preview", juce::var(obj), resp, 120000))
    {
        outWav = resp.getProperty("path", {}).toString();
        return outWav.isNotEmpty();
    }
    error = resp.getProperty("detail", {}).toString();
    if (error.isEmpty())
        error = "Backend did not answer";
    return false;
}

bool BackendClient::revealFile(const juce::String& path) const
{
    auto* obj = new juce::DynamicObject();
    obj->setProperty("path", path);
    juce::var resp;
    return httpPostJson("/reveal", juce::var(obj), resp, 3000);
}
