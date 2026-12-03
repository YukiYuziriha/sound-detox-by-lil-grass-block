#include <JuceHeader.h>

#if JUCE_WINDOWS
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
 #include <shellapi.h>
#endif

namespace
{
const juce::Colour kBgDark      = juce::Colour(0xff14171d);
const juce::Colour kPanelBg     = juce::Colour(0xff1d222b);
const juce::Colour kAccent      = juce::Colour(0xff38bdf8);
const juce::Colour kAccentGreen = juce::Colour(0xff10b981);
const juce::Colour kTextMain    = juce::Colour(0xffe6edf3);
const juce::Colour kTextMuted   = juce::Colour(0xff8b949e);

struct DetectedEnv
{
    juce::File projectRoot;
    juce::File synthVst3;
    juce::File fxVst3;
    juce::String defaultVst3Dir { "C:\\Program Files\\Common Files\\VST3" };
    juce::String s1Plugin;
    juce::String s2Plugin;
    juce::String s1Presets;
    juce::String s2Presets;
};

juce::File findProjectRoot()
{
    auto dir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
    for (int i = 0; i < 8; ++i)
    {
        if (dir.getChildFile("server.py").existsAsFile())
            return dir;
        auto parent = dir.getParentDirectory();
        if (parent == dir)
            break;
        dir = parent;
    }
    auto cwd = juce::File::getCurrentWorkingDirectory();
    if (cwd.getChildFile("server.py").existsAsFile())
        return cwd;
    return juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
}

DetectedEnv detectEnvironment()
{
    DetectedEnv env;
    env.projectRoot = findProjectRoot();

    auto buildDir = env.projectRoot
                        .getChildFile("plugin")
                        .getChildFile("build");

    auto synthInBuild = buildDir
                            .getChildFile("SerumFinder_artefacts")
                            .getChildFile("Release")
                            .getChildFile("VST3")
                            .getChildFile("Serum Finder.vst3");
    auto fxInBuild = buildDir
                         .getChildFile("SerumFinderFX_artefacts")
                         .getChildFile("Release")
                         .getChildFile("VST3")
                         .getChildFile("Serum Finder FX.vst3");
    auto localDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();

    env.synthVst3 = synthInBuild.exists() ? synthInBuild : localDir.getChildFile("Serum Finder.vst3");
    env.fxVst3 = fxInBuild.exists() ? fxInBuild : localDir.getChildFile("Serum Finder FX.vst3");

    auto progFiles = juce::File::getSpecialLocation(juce::File::globalApplicationsDirectory);
    auto commonVst3 = progFiles.getChildFile("Common Files").getChildFile("VST3");
    if (commonVst3.exists())
        env.defaultVst3Dir = commonVst3.getFullPathName();

    juce::Array<juce::File> s1Candidates {
        progFiles.getChildFile("VstPlugins").getChildFile("Xfer").getChildFile("Serum_x64.dll"),
        progFiles.getChildFile("VstPlugins").getChildFile("Serum_x64.dll"),
        progFiles.getChildFile("Steinberg").getChildFile("VstPlugins").getChildFile("Xfer").getChildFile("Serum_x64.dll"),
        commonVst3.getChildFile("Xfer").getChildFile("Serum.vst3"),
        commonVst3.getChildFile("Serum.vst3")
    };
    for (const auto& c : s1Candidates)
    {
        if (c.exists())
        {
            env.s1Plugin = c.getFullPathName();
            break;
        }
    }

    juce::Array<juce::File> s2Candidates {
        commonVst3.getChildFile("Serum2.vst3"),
        commonVst3.getChildFile("Xfer").getChildFile("Serum2.vst3")
    };
    for (const auto& c : s2Candidates)
    {
        if (c.exists())
        {
            env.s2Plugin = c.getFullPathName();
            break;
        }
    }

    auto docs = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory);
    auto s1Dir = docs.getChildFile("Xfer").getChildFile("Serum Presets").getChildFile("Presets");
    if (!s1Dir.isDirectory())
    {
        auto od = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                      .getChildFile("OneDrive").getChildFile("Documents")
                      .getChildFile("Xfer").getChildFile("Serum Presets").getChildFile("Presets");
        if (od.isDirectory())
            s1Dir = od;
    }
    if (s1Dir.isDirectory())
        env.s1Presets = s1Dir.getFullPathName();

    auto s2Dir = docs.getChildFile("Xfer").getChildFile("Serum 2 Presets").getChildFile("Presets");
    if (!s2Dir.isDirectory())
    {
        auto od = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                      .getChildFile("OneDrive").getChildFile("Documents")
                      .getChildFile("Xfer").getChildFile("Serum 2 Presets").getChildFile("Presets");
        if (od.isDirectory())
            s2Dir = od;
    }
    if (s2Dir.isDirectory())
        env.s2Presets = s2Dir.getFullPathName();

    return env;
}

bool isDirectoryDirectlyWritable(const juce::File& dir)
{
    if (!dir.isDirectory() && !dir.createDirectory())
        return false;
    auto probe = dir.getChildFile(".serum_finder_write_test_" + juce::String(juce::Time::getMillisecondCounter()));
    if (!probe.create())
        return false;
    probe.deleteFile();
    return true;
}

bool writeBackendDiscovery(const juce::File& projectRoot, juce::String& outError)
{
    auto appData = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
    auto sfDir = appData.getChildFile("SerumFinder");
    if (!sfDir.createDirectory())
    {
        outError = "Failed to create " + sfDir.getFullPathName();
        return false;
    }

    auto venvScripts = projectRoot.getChildFile(".venv").getChildFile("Scripts");
    auto pyExe = venvScripts.getChildFile("python.exe");
    auto pywExe = venvScripts.getChildFile("pythonw.exe");
    if (!pywExe.existsAsFile())
        pywExe = pyExe;

    auto* obj = new juce::DynamicObject();
    obj->setProperty("project_root", projectRoot.getFullPathName());
    obj->setProperty("python_exe", pyExe.getFullPathName());
    obj->setProperty("pythonw_exe", pywExe.getFullPathName());
    obj->setProperty("server_script", projectRoot.getChildFile("server.py").getFullPathName());
    obj->setProperty("host", "127.0.0.1");
    obj->setProperty("port", 8765);

    auto target = sfDir.getChildFile("backend.json");
    if (!target.replaceWithText(juce::JSON::toString(juce::var(obj), false)))
    {
        outError = "Failed to write " + target.getFullPathName();
        return false;
    }
    return true;
}

bool writeProjectConfig(const juce::File& projectRoot,
                        const juce::String& s1Plugin,
                        const juce::String& s2Plugin,
                        const juce::String& s1Presets,
                        const juce::String& s2Presets,
                        juce::String& outError)
{
    auto cfgFile = projectRoot.getChildFile("config.json");
    juce::var existing;
    if (cfgFile.existsAsFile())
        existing = juce::JSON::parse(cfgFile);

    auto* obj = existing.getDynamicObject();
    if (obj == nullptr)
        existing = juce::var(obj = new juce::DynamicObject());

    obj->setProperty("serum1_plugin_path", s1Plugin.trim());
    obj->setProperty("serum2_plugin_path", s2Plugin.trim());

    juce::Array<juce::var> libs;
    if (s1Presets.trim().isNotEmpty())
    {
        auto* l1 = new juce::DynamicObject();
        l1->setProperty("name", "Serum 1 Presets");
        l1->setProperty("synth", "serum1");
        l1->setProperty("path", s1Presets.trim());
        l1->setProperty("enabled", true);
        libs.add(juce::var(l1));
    }
    if (s2Presets.trim().isNotEmpty())
    {
        auto* l2 = new juce::DynamicObject();
        l2->setProperty("name", "Serum 2 Presets");
        l2->setProperty("synth", "serum2");
        l2->setProperty("path", s2Presets.trim());
        l2->setProperty("enabled", true);
        libs.add(juce::var(l2));
    }
    obj->setProperty("preset_libraries", libs);

    if (!cfgFile.replaceWithText(juce::JSON::toString(existing, false)))
    {
        outError = "Failed to write " + cfgFile.getFullPathName();
        return false;
    }
    return true;
}

bool runElevatedBatchScript(const juce::String& batchBody, juce::String& outError)
{
#if JUCE_WINDOWS
    auto batFile = juce::File::getSpecialLocation(juce::File::tempDirectory)
                       .getChildFile("serum_finder_install_" + juce::String(juce::Time::getMillisecondCounter()) + ".bat");
    if (!batFile.replaceWithText("@echo off\r\n" + batchBody + "\r\n"))
    {
        outError = "Failed to write temporary installer batch script.";
        return false;
    }

    SHELLEXECUTEINFOW sei {};
    sei.cbSize = sizeof(sei);
    sei.fMask = SEE_MASK_NOCLOSEPROCESS;
    sei.lpVerb = L"runas";
    sei.lpFile = L"cmd.exe";
    juce::String params = "/c \"" + batFile.getFullPathName() + "\"";
    auto paramsW = params.toWideCharPointer();
    sei.lpParameters = paramsW;
    sei.nShow = SW_HIDE;

    if (!ShellExecuteExW(&sei))
    {
        const DWORD err = GetLastError();
        batFile.deleteFile();
        outError = (err == ERROR_CANCELLED) ? "Administrator prompt was cancelled." : ("UAC launch failed (code " + juce::String((int) err) + ").");
        return false;
    }

    DWORD exitCode = 1;
    if (sei.hProcess != nullptr)
    {
        WaitForSingleObject(sei.hProcess, 60000);
        GetExitCodeProcess(sei.hProcess, &exitCode);
        CloseHandle(sei.hProcess);
    }
    batFile.deleteFile();
    if (exitCode != 0)
    {
        outError = "Elevated copy exited with code " + juce::String((int) exitCode);
        return false;
    }
    return true;
#else
    juce::ignoreUnused(batchBody);
    outError = "Elevated install is only implemented on Windows.";
    return false;
#endif
}

bool performInstall(const DetectedEnv& env,
                    const juce::File& targetVst3Dir,
                    bool installSynth,
                    bool installFx,
                    bool writeConfig,
                    const juce::String& s1Plugin,
                    const juce::String& s2Plugin,
                    const juce::String& s1Presets,
                    const juce::String& s2Presets,
                    juce::String& outMessage)
{
    if (!installSynth && !installFx)
    {
        outMessage = "Select at least one VST3 plugin to install.";
        return false;
    }

    juce::Array<juce::File> bundles;
    if (installSynth)
    {
        if (!env.synthVst3.exists())
        {
            outMessage = "Missing built bundle: " + env.synthVst3.getFullPathName();
            return false;
        }
        bundles.add(env.synthVst3);
    }
    if (installFx)
    {
        if (!env.fxVst3.exists())
        {
            outMessage = "Missing built bundle: " + env.fxVst3.getFullPathName();
            return false;
        }
        bundles.add(env.fxVst3);
    }

    juce::String err;
    if (!writeBackendDiscovery(env.projectRoot, err))
    {
        outMessage = err;
        return false;
    }

    if (writeConfig && env.projectRoot.getChildFile("server.py").existsAsFile())
    {
        if (!writeProjectConfig(env.projectRoot, s1Plugin, s2Plugin, s1Presets, s2Presets, err))
        {
            outMessage = err;
            return false;
        }
    }

    if (isDirectoryDirectlyWritable(targetVst3Dir))
    {
        for (const auto& src : bundles)
        {
            auto dst = targetVst3Dir.getChildFile(src.getFileName());
            if (dst.exists())
                dst.deleteRecursively();
            if (!src.copyDirectoryTo(dst))
            {
                outMessage = "Failed to copy " + src.getFileName() + " to " + targetVst3Dir.getFullPathName();
                return false;
            }
        }
    }
    else
    {
        juce::String bat;
        bat << "if not exist \"" << targetVst3Dir.getFullPathName() << "\" mkdir \"" << targetVst3Dir.getFullPathName() << "\" || exit /b 1\r\n";
        for (const auto& src : bundles)
        {
            auto dst = targetVst3Dir.getChildFile(src.getFileName());
            bat << "if exist \"" << dst.getFullPathName() << "\" rmdir /s /q \"" << dst.getFullPathName() << "\"\r\n";
            bat << "xcopy \"" << src.getFullPathName() << "\" \"" << dst.getFullPathName() << "\\\" /E /I /H /Y >nul || exit /b 1\r\n";
        }
        if (!runElevatedBatchScript(bat, err))
        {
            outMessage = err;
            return false;
        }
    }

    for (const auto& src : bundles)
    {
        auto dst = targetVst3Dir.getChildFile(src.getFileName());
        if (!dst.exists())
        {
            outMessage = "Verification failed: " + dst.getFullPathName() + " not found after install.";
            return false;
        }
    }

    outMessage = "Installed! In FL Studio: Options -> Manage plugins -> Find installed plugins.";
    return true;
}

bool performUninstall(const juce::File& targetVst3Dir, juce::String& outMessage)
{
    juce::StringArray names { "Serum Finder.vst3", "Serum Finder FX.vst3" };
    if (isDirectoryDirectlyWritable(targetVst3Dir))
    {
        for (const auto& n : names)
        {
            auto dst = targetVst3Dir.getChildFile(n);
            if (dst.exists() && !dst.deleteRecursively())
            {
                outMessage = "Failed to remove " + dst.getFullPathName();
                return false;
            }
        }
    }
    else
    {
        juce::String bat;
        for (const auto& n : names)
        {
            auto dst = targetVst3Dir.getChildFile(n);
            bat << "if exist \"" << dst.getFullPathName() << "\" rmdir /s /q \"" << dst.getFullPathName() << "\"\r\n";
        }
        juce::String err;
        if (!runElevatedBatchScript(bat, err))
        {
            outMessage = err;
            return false;
        }
    }
    outMessage = "Uninstalled Serum Finder VST3 plugins from " + targetVst3Dir.getFullPathName();
    return true;
}
// Runs `python index_library.py --json-progress` and reports parsed progress lines.
// Indexing is resumable, so stopping (or closing the installer) loses at most the presets in flight.
class IndexRunner : public juce::Thread
{
public:
    struct Progress
    {
        int total = 0, indexed = 0, failed = 0, pending = 0;
        juce::String current, log;
        bool done = false;
    };

    // Both are called on the indexer thread; the owner hops to the message thread itself.
    std::function<void(const Progress&)> onProgress;
    std::function<void(bool ok, const juce::String& message)> onFinished;

    explicit IndexRunner(juce::File root) : juce::Thread("SerumFinderIndexer"), projectRoot(std::move(root)) {}
    ~IndexRunner() override { stop(); }

    void stop()
    {
        signalThreadShouldExit();
        process.kill();
        stopThread(5000);
    }

    void run() override
    {
        auto pyExe = projectRoot.getChildFile(".venv").getChildFile("Scripts").getChildFile("python.exe");
        auto script = projectRoot.getChildFile("index_library.py");
        if (!pyExe.existsAsFile() || !script.existsAsFile())
        {
            finish(false, "Python environment not found: " + pyExe.getFullPathName());
            return;
        }

        juce::StringArray cmd { pyExe.getFullPathName(), "-u", script.getFullPathName(), "--json-progress" };
        if (!process.start(cmd, juce::ChildProcess::wantStdOut))
        {
            finish(false, "Failed to start the indexer.");
            return;
        }

        Progress last;
        juce::String pending;
        char buf[4096];
        while (!threadShouldExit())
        {
            const int n = process.readProcessOutput(buf, (int) sizeof(buf));
            if (n <= 0)
            {
                if (!process.isRunning())
                    break;
                wait(50);
                continue;
            }
            pending += juce::String::fromUTF8(buf, n);
            int nl;
            while ((nl = pending.indexOfChar('\n')) >= 0)
            {
                auto line = pending.substring(0, nl).trim();
                pending = pending.substring(nl + 1);
                auto v = juce::JSON::parse(line);
                if (!v.isObject())
                    continue;
                auto pick = [&v](const char* key, int fallback) {
                    return v.hasProperty(key) ? (int) v[key] : fallback;
                };
                last.total = pick("total", last.total);
                last.indexed = pick("indexed", last.indexed);
                last.failed = pick("failed", last.failed);
                last.pending = pick("pending", last.pending);
                if (v.hasProperty("current_preset"))
                    last.current = v["current_preset"].toString();
                if (v.hasProperty("log"))
                    last.log = v["log"].toString();
                last.done = (bool) v.getProperty("done", false);
                if (onProgress)
                    onProgress(last);
            }
        }

        if (threadShouldExit())
        {
            process.kill();
            finish(false, "Indexing paused. Press Index Presets to continue where it stopped.");
            return;
        }
        const auto code = process.getExitCode();
        if (last.done && code == 0)
            finish(true, "Library indexed: " + juce::String(last.indexed) + " presets ready"
                             + (last.failed > 0 ? " (" + juce::String(last.failed) + " could not be rendered)." : "."));
        else
            finish(false, "Indexer stopped with exit code " + juce::String((int) code) + ". Last: " + last.log);
    }

private:
    void finish(bool ok, const juce::String& message)
    {
        if (onFinished)
            onFinished(ok, message);
    }

    juce::File projectRoot;
    juce::ChildProcess process;
};
} // namespace

class InstallerContentComponent : public juce::Component
{
public:
    InstallerContentComponent()
    {
        setSize(580, 560);

        titleLabel.setText("SERUM FINDER INSTALLER", juce::dontSendNotification);
        titleLabel.setFont(juce::Font(juce::FontOptions(19.0f, juce::Font::bold)));
        titleLabel.setColour(juce::Label::textColourId, kAccent);
        addAndMakeVisible(titleLabel);

        subtitleLabel.setText("Installs Synth (Channel Rack) + FX (Mixer) VST3 & configures Serum 1/2 paths", juce::dontSendNotification);
        subtitleLabel.setColour(juce::Label::textColourId, kTextMuted);
        addAndMakeVisible(subtitleLabel);

        synthToggle.setButtonText("Serum Finder.vst3  (Synth / Channel Rack)");
        synthToggle.setToggleState(true, juce::dontSendNotification);
        fxToggle.setButtonText("Serum Finder FX.vst3  (Effect / Mixer Track Capture)");
        fxToggle.setToggleState(true, juce::dontSendNotification);
        addAndMakeVisible(synthToggle);
        addAndMakeVisible(fxToggle);

        auto setupRow = [this](juce::Label& lbl, const juce::String& text, juce::TextEditor& ed, juce::TextButton& btn) {
            lbl.setText(text, juce::dontSendNotification);
            lbl.setColour(juce::Label::textColourId, kTextMain);
            ed.setColour(juce::TextEditor::backgroundColourId, kPanelBg);
            ed.setColour(juce::TextEditor::textColourId, kTextMain);
            addAndMakeVisible(lbl);
            addAndMakeVisible(ed);
            addAndMakeVisible(btn);
        };

        setupRow(vst3DirLbl, "VST3 Folder:", vst3DirEdit, vst3DirBtn);
        setupRow(s1PluginLbl, "Serum 1 Plugin:", s1PluginEdit, s1PluginBtn);
        setupRow(s2PluginLbl, "Serum 2 Plugin:", s2PluginEdit, s2PluginBtn);
        setupRow(s1LibLbl, "Serum 1 Presets:", s1LibEdit, s1LibBtn);
        setupRow(s2LibLbl, "Serum 2 Presets:", s2LibEdit, s2LibBtn);

        vst3DirBtn.onClick = [this] { browseFolder(vst3DirEdit, "Select VST3 Installation Folder"); };
        s1PluginBtn.onClick = [this] { browseFile(s1PluginEdit, "Select Serum 1 Plugin", "*.dll;*.vst3"); };
        s2PluginBtn.onClick = [this] { browseFolder(s2PluginEdit, "Select Serum2.vst3 Bundle"); };
        s1LibBtn.onClick = [this] { browseFolder(s1LibEdit, "Select Serum 1 Presets Folder"); };
        s2LibBtn.onClick = [this] { browseFolder(s2LibEdit, "Select Serum 2 Presets Folder"); };

        installBtn.setColour(juce::TextButton::buttonColourId, kAccentGreen);
        installBtn.setColour(juce::TextButton::textColourOffId, juce::Colours::black);
        installBtn.onClick = [this] { onInstallClicked(); };
        detectBtn.onClick = [this] { refreshAutoDetect(); };
        uninstallBtn.onClick = [this] { onUninstallClicked(); };
        addAndMakeVisible(installBtn);
        addAndMakeVisible(detectBtn);
        addAndMakeVisible(uninstallBtn);

        statusLabel.setColour(juce::Label::textColourId, kTextMuted);
        addAndMakeVisible(statusLabel);

        indexTitle.setText("Preset library index", juce::dontSendNotification);
        indexTitle.setFont(juce::Font(juce::FontOptions(14.0f, juce::Font::bold)));
        indexTitle.setColour(juce::Label::textColourId, kTextMain);
        addAndMakeVisible(indexTitle);
        progressBar.setColour(juce::ProgressBar::foregroundColourId, kAccent);
        progressBar.setColour(juce::ProgressBar::backgroundColourId, kPanelBg);
        progressBar.setPercentageDisplay(true);
        addAndMakeVisible(progressBar);
        indexInfo.setColour(juce::Label::textColourId, kTextMuted);
        indexInfo.setText("Every preset is rendered once (locally, through your Serum) so the plugin can match samples instantly. "
                          "Runs after Install; can be paused and resumed.",
                          juce::dontSendNotification);
        indexInfo.setJustificationType(juce::Justification::topLeft);
        addAndMakeVisible(indexInfo);
        indexBtn.onClick = [this] { runner != nullptr ? stopIndexing() : startIndexing(); };
        addAndMakeVisible(indexBtn);

        refreshAutoDetect();
    }

    ~InstallerContentComponent() override
    {
        runner.reset();  // kills the indexer process; progress so far is kept
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(kBgDark);
        g.setColour(kPanelBg);
        g.fillRect(0, 0, getWidth(), 62);
    }

    void resized() override
    {
        auto area = getLocalBounds();
        auto header = area.removeFromTop(62).reduced(16, 8);
        titleLabel.setBounds(header.removeFromTop(26));
        subtitleLabel.setBounds(header);

        auto body = area.reduced(16, 12);
        synthToggle.setBounds(body.removeFromTop(24));
        fxToggle.setBounds(body.removeFromTop(24));
        body.removeFromTop(10);

        auto placeRow = [&](juce::Label& lbl, juce::TextEditor& ed, juce::TextButton& btn) {
            auto r = body.removeFromTop(26);
            lbl.setBounds(r.removeFromLeft(130));
            btn.setBounds(r.removeFromRight(36).reduced(2, 0));
            ed.setBounds(r.reduced(2, 1));
            body.removeFromTop(8);
        };

        placeRow(vst3DirLbl, vst3DirEdit, vst3DirBtn);
        placeRow(s1PluginLbl, s1PluginEdit, s1PluginBtn);
        placeRow(s2PluginLbl, s2PluginEdit, s2PluginBtn);
        placeRow(s1LibLbl, s1LibEdit, s1LibBtn);
        placeRow(s2LibLbl, s2LibEdit, s2LibBtn);

        body.removeFromTop(8);
        auto actions = body.removeFromTop(34);
        installBtn.setBounds(actions.removeFromLeft(150).reduced(0, 1));
        actions.removeFromLeft(10);
        detectBtn.setBounds(actions.removeFromLeft(130).reduced(0, 1));
        uninstallBtn.setBounds(actions.removeFromRight(110).reduced(0, 1));

        body.removeFromTop(12);
        statusLabel.setBounds(body.removeFromTop(28));

        body.removeFromTop(10);
        auto idxHeader = body.removeFromTop(26);
        indexBtn.setBounds(idxHeader.removeFromRight(130).reduced(0, 1));
        indexTitle.setBounds(idxHeader);
        body.removeFromTop(6);
        progressBar.setBounds(body.removeFromTop(20));
        body.removeFromTop(6);
        indexInfo.setBounds(body.removeFromTop(44));
    }

private:
    void refreshAutoDetect()
    {
        env = detectEnvironment();
        vst3DirEdit.setText(env.defaultVst3Dir, false);
        s1PluginEdit.setText(env.s1Plugin, false);
        s2PluginEdit.setText(env.s2Plugin, false);
        s1LibEdit.setText(env.s1Presets, false);
        s2LibEdit.setText(env.s2Presets, false);
        statusLabel.setColour(juce::Label::textColourId, kTextMuted);
        statusLabel.setText("Ready. Project: " + env.projectRoot.getFullPathName(), juce::dontSendNotification);
    }

    void onInstallClicked()
    {
        juce::String msg;
        bool ok = performInstall(env,
                                 juce::File(vst3DirEdit.getText().trim()),
                                 synthToggle.getToggleState(),
                                 fxToggle.getToggleState(),
                                 true,
                                 s1PluginEdit.getText(),
                                 s2PluginEdit.getText(),
                                 s1LibEdit.getText(),
                                 s2LibEdit.getText(),
                                 msg);
        statusLabel.setColour(juce::Label::textColourId, ok ? kAccentGreen : juce::Colour(0xfff87171));
        statusLabel.setText(msg, juce::dontSendNotification);
        if (ok && runner == nullptr)
            startIndexing();
    }

    void startIndexing()
    {
        runner = std::make_unique<IndexRunner>(env.projectRoot);
        juce::Component::SafePointer<InstallerContentComponent> safe(this);
        runner->onProgress = [safe](const IndexRunner::Progress& p) {
            juce::MessageManager::callAsync([safe, p] {
                if (safe != nullptr)
                    safe->showProgress(p);
            });
        };
        runner->onFinished = [safe](bool ok, const juce::String& message) {
            juce::MessageManager::callAsync([safe, ok, message] {
                if (safe != nullptr)
                    safe->indexingFinished(ok, message);
            });
        };
        indexStartMs = juce::Time::getMillisecondCounterHiRes();
        doneAtStart = -1;
        progressValue = -1.0;  // indeterminate until the first counts arrive
        indexBtn.setButtonText("Stop");
        indexInfo.setColour(juce::Label::textColourId, kTextMuted);
        indexInfo.setText("Scanning preset folders...", juce::dontSendNotification);
        runner->startThread();
    }

    void stopIndexing()
    {
        indexBtn.setEnabled(false);
        indexInfo.setText("Stopping...", juce::dontSendNotification);
        juce::Component::SafePointer<InstallerContentComponent> safe(this);
        juce::MessageManager::callAsync([safe] {
            if (safe != nullptr && safe->runner != nullptr)
                safe->runner->stop();  // run() then reports "paused" through onFinished
        });
    }

    void showProgress(const IndexRunner::Progress& p)
    {
        if (runner == nullptr || p.total <= 0)
            return;
        const int done = p.indexed + p.failed;
        if (doneAtStart < 0)
        {
            doneAtStart = done;
            indexStartMs = juce::Time::getMillisecondCounterHiRes();
        }
        progressValue = juce::jlimit(0.0, 1.0, (double) done / (double) p.total);

        juce::String eta;
        const double elapsedSec = (juce::Time::getMillisecondCounterHiRes() - indexStartMs) / 1000.0;
        const int doneThisRun = done - doneAtStart;
        if (doneThisRun >= 20 && elapsedSec > 5.0)
        {
            const int remainingMin = (int) std::ceil((p.total - done) * (elapsedSec / doneThisRun) / 60.0);
            eta = "  ~" + juce::String(juce::jmax(1, remainingMin)) + " min left";
        }
        indexInfo.setText(juce::String(p.indexed) + " / " + juce::String(p.total) + " presets indexed" + eta
                              + "\n" + (p.current.isNotEmpty() ? p.current : p.log),
                          juce::dontSendNotification);
    }

    void indexingFinished(bool ok, const juce::String& message)
    {
        runner.reset();
        indexBtn.setEnabled(true);
        indexBtn.setButtonText("Index Presets");
        if (ok)
            progressValue = 1.0;
        indexInfo.setColour(juce::Label::textColourId, ok ? kAccentGreen : kTextMuted);
        indexInfo.setText(message, juce::dontSendNotification);
    }

    void onUninstallClicked()
    {
        juce::String msg;
        bool ok = performUninstall(juce::File(vst3DirEdit.getText().trim()), msg);
        statusLabel.setColour(juce::Label::textColourId, ok ? kAccent : juce::Colour(0xfff87171));
        statusLabel.setText(msg, juce::dontSendNotification);
    }

    void browseFolder(juce::TextEditor& target, const juce::String& title)
    {
        chooser = std::make_unique<juce::FileChooser>(title, juce::File(target.getText()), "*");
        chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                             [&target](const juce::FileChooser& fc) {
                                 auto r = fc.getResult();
                                 if (r.exists())
                                     target.setText(r.getFullPathName(), false);
                             });
    }

    void browseFile(juce::TextEditor& target, const juce::String& title, const juce::String& patterns)
    {
        chooser = std::make_unique<juce::FileChooser>(title, juce::File(target.getText()), patterns);
        chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                             [&target](const juce::FileChooser& fc) {
                                 auto r = fc.getResult();
                                 if (r.exists())
                                     target.setText(r.getFullPathName(), false);
                             });
    }

    DetectedEnv env;
    juce::Label titleLabel, subtitleLabel;
    juce::ToggleButton synthToggle, fxToggle;
    juce::Label vst3DirLbl, s1PluginLbl, s2PluginLbl, s1LibLbl, s2LibLbl;
    juce::TextEditor vst3DirEdit, s1PluginEdit, s2PluginEdit, s1LibEdit, s2LibEdit;
    juce::TextButton vst3DirBtn { "..." }, s1PluginBtn { "..." }, s2PluginBtn { "..." }, s1LibBtn { "..." }, s2LibBtn { "..." };
    juce::TextButton installBtn { "Install" }, detectBtn { "Auto-Detect" }, uninstallBtn { "Uninstall" };
    juce::Label statusLabel;
    juce::Label indexTitle, indexInfo;
    double progressValue = 0.0;
    juce::ProgressBar progressBar { progressValue };
    juce::TextButton indexBtn { "Index Presets" };
    std::unique_ptr<IndexRunner> runner;
    double indexStartMs = 0.0;
    int doneAtStart = -1;
    std::unique_ptr<juce::FileChooser> chooser;
};

class InstallerWindow : public juce::DocumentWindow
{
public:
    InstallerWindow()
        : DocumentWindow("Serum Finder Installer", kBgDark, DocumentWindow::closeButton | DocumentWindow::minimiseButton)
    {
        setUsingNativeTitleBar(true);
        setContentOwned(new InstallerContentComponent(), true);
        centreWithSize(getWidth(), getHeight());
        setVisible(true);
    }

    void closeButtonPressed() override
    {
        juce::JUCEApplication::getInstance()->systemRequestedQuit();
    }
};

class SerumFinderInstallerApp : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override { return "Serum Finder Installer"; }
    const juce::String getApplicationVersion() override { return "1.0.0"; }

    void initialise(const juce::String& commandLine) override
    {
        juce::StringArray tokens;
        tokens.addTokens(commandLine, true);
        if (tokens.contains("--silent"))
        {
            auto env = detectEnvironment();
            juce::String vst3Dir = env.defaultVst3Dir;
            for (int i = 0; i < tokens.size() - 1; ++i)
            {
                if (tokens[i] == "--vst3-dir")
                    vst3Dir = tokens[i + 1].unquoted();
            }
            const bool writeConfig = !tokens.contains("--dry-config");
            juce::String msg;
            bool ok = performInstall(env,
                                     juce::File(vst3Dir),
                                     true,
                                     true,
                                     writeConfig,
                                     env.s1Plugin,
                                     env.s2Plugin,
                                     env.s1Presets,
                                     env.s2Presets,
                                     msg);
            std::printf("%s\n", msg.toRawUTF8());
            setApplicationReturnValue(ok ? 0 : 1);
            quit();
            return;
        }

        mainWindow = std::make_unique<InstallerWindow>();
    }

    void shutdown() override
    {
        mainWindow.reset();
    }

private:
    std::unique_ptr<InstallerWindow> mainWindow;
};

START_JUCE_APPLICATION(SerumFinderInstallerApp)
