#include "BackendClient.h"

#include <mutex>

namespace
{
// The backend server is one per machine, so the process handle and the lock that guards
// spawning it are shared by every plugin instance and every background thread.
std::mutex& serverSpawnMutex()
{
    static std::mutex m;
    return m;
}

std::unique_ptr<juce::ChildProcess>& serverProcess()
{
    static std::unique_ptr<juce::ChildProcess> p;
    return p;
}

constexpr auto outdatedBackendMessage = "Backend does not support samples. Restart the updated backend and reopen your DAW.";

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

BackendDiscovery BackendClient::loadDiscovery() const
{
    BackendDiscovery info;
    auto appData = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
#if JUCE_MAC
    appData = appData.getChildFile("Application Support");
#endif
    auto discoveryFile = appData.getChildFile("SerumFinder").getChildFile("backend.json");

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
                       .withExtraHeaders("Content-Type: application/json; charset=utf-8\r\n")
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

bool BackendClient::checkSampleCapability(bool& supported, juce::String& outError) const
{
    juce::var health;
    if (!checkHealth(health) || health.getDynamicObject() == nullptr)
    {
        outError = "Cannot check backend version. Restart the backend and try again.";
        return false;
    }
    supported = health.hasProperty("sample_count");
    return true;
}

bool BackendClient::ensureBackendStarted()
{
    juce::var health;
    if (checkHealth(health))
        return true;

    // Serialise both within this process and across bridged/separate DAW processes
    std::lock_guard<std::mutex> lock(serverSpawnMutex());
    juce::InterProcessLock ipcLock("SerumFinderServerSpawn");
    struct ScopedIpcUnlock
    {
        juce::InterProcessLock& l;
        bool locked;
        ~ScopedIpcUnlock() { if (locked) l.exit(); }
    } ipcGuard { ipcLock, ipcLock.enter(45000) };

    if (checkHealth(health))
        return true;  // started by another caller or process while we waited for the lock

    auto& proc = serverProcess();
    if (proc == nullptr || !proc->isRunning())
    {
        auto disc = loadDiscovery();
        juce::String exe = disc.pythonwExe.isNotEmpty() ? disc.pythonwExe : disc.pythonExe;
        if (exe.isEmpty() || disc.serverScript.isEmpty())
            return false;

        if (!juce::File(exe).existsAsFile() || !juce::File(disc.serverScript).existsAsFile())
            return false;

        proc = std::make_unique<juce::ChildProcess>();
        juce::StringArray args;
        args.add(exe);
        args.add("-X");
        args.add("utf8");
        args.add(disc.serverScript);

        if (!proc->start(args, 0))
        {
            proc.reset();
            return false;
        }
    }

    // A cold start (importing PyTorch + loading the CLAP model) can take well over 5 s.
    // Bound by wall-clock time so Windows loopback connect timeouts (~1-2 s) don't turn this into minutes.
    const double deadlineMs = juce::Time::getMillisecondCounterHiRes() + 45000.0;
    while (juce::Time::getMillisecondCounterHiRes() < deadlineMs)
    {
        juce::Thread::sleep(250);
        if (checkHealth(health))
            return true;
        if (!proc->isRunning())
            return checkHealth(health);  // another process may have won the port race
    }
    return checkHealth(health);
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
    // Legacy /config reads hide sample sources too, so even a preset-only payload may overwrite them.
    bool supportsSamples = false;
    if (!checkSampleCapability(supportsSamples, outError))
        return false;
    if (!supportsSamples)
    {
        outError = outdatedBackendMessage;
        return false;
    }

    juce::var resp;
    if (!httpPostJson("/config", configJson, resp, 15000))
    {
        outError = detailFrom(resp, "Failed to reach backend /config endpoint.");
        return false;
    }
    return true;
}

bool BackendClient::searchAudioFile(const juce::File& audioFile,
                                    int topK,
                                    const juce::String& synthFilter,
                                    bool excludeArps,
                                    bool includeSamples,
                                    bool includePresets,
                                    double startSec,
                                    double endSec,
                                    juce::Array<SearchMatch>& outMatches,
                                    int& outIndexedTotal,
                                    juce::String& outError) const
{
    outMatches.clear();
    outIndexedTotal = 0;

    if (!audioFile.existsAsFile())
    {
        outError = "Audio file does not exist.";
        return false;
    }

    bool supportsSamples = false;
    if (!checkSampleCapability(supportsSamples, outError))
        return false;
    if (!supportsSamples && (includeSamples || !includePresets))
    {
        outError = outdatedBackendMessage;
        return false;
    }

    auto* reqObj = new juce::DynamicObject();
    reqObj->setProperty("path", audioFile.getFullPathName());
    reqObj->setProperty("top_k", topK);
    reqObj->setProperty("synth", synthFilter);
    reqObj->setProperty("exclude_arps", excludeArps);
    if (supportsSamples)
    {
        reqObj->setProperty("include_samples", includeSamples);
        reqObj->setProperty("include_presets", includePresets);
    }
    if (endSec > startSec && startSec >= 0.0)
    {
        reqObj->setProperty("start_sec", startSec);
        reqObj->setProperty("end_sec", endSec);
    }

    auto jsonText = juce::JSON::toString(juce::var(reqObj), true);
    juce::URL url = juce::URL(getBaseUrl() + "/search-path").withPOSTData(jsonText);

    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders("Content-Type: application/json; charset=utf-8\r\n")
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
                m.synth = obj->getProperty("synth").toString();
                m.libraryName = obj->getProperty("library_name").toString();
                m.extension = obj->getProperty("extension").toString();
                m.scorePct = static_cast<double>(obj->getProperty("score_pct"));
                m.cosine = static_cast<double>(obj->getProperty("cosine"));
                m.presetPath = obj->getProperty("preset_path").toString();
                m.previewWavPath = obj->getProperty("preview_wav_path").toString();
                m.isSample = obj->getProperty("source").toString() == "sample";
                if (m.isSample && m.presetName.isEmpty() && m.presetPath.isNotEmpty())
                    m.presetName = juce::File(m.presetPath).getFileName();
                m.alsoInText = obj->getProperty("also_in_text").toString();
                if (auto* alsoArr = obj->getProperty("also_in").getArray())
                    m.duplicateCount = alsoArr->size();
                outMatches.add(m);
            }
        }
    }
    return true;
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

bool BackendClient::revealFile(const juce::String& path) const
{
    auto* obj = new juce::DynamicObject();
    obj->setProperty("path", path);
    juce::var resp;
    return httpPostJson("/reveal", juce::var(obj), resp, 3000);
}
