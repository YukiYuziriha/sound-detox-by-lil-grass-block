// Sound Detox Setup (SoundDetoxSetup): three-step installer.
//   1. Setup    - Serum 2 plugin path, preset folders, VST3 destination
//   2. Install  - deploys the plugins and Windows app, then indexes the configured libraries
//   3. Done     - how to open the plugin in your DAW
// The window refuses to close silently while indexing: the plugin can only find presets
// that are already indexed, so leaving early is a common reason for "it finds nothing".

#include <JuceHeader.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "../Source/LibraryFolderScan.h"
#include "../Source/SFTheme.h"
#include "../Source/SFLogo.h"

#if JUCE_WINDOWS
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
 #include <objbase.h>
 #include <shellapi.h>
 #include <restartmanager.h>
#endif

namespace
{
juce::String u8(const char* text) { return juce::String(juce::CharPointer_UTF8(text)); }

juce::String withThousands(int n)
{
    auto s = juce::String(n);
    for (int i = s.length() - 3; i > 0; i -= 3)
        s = s.substring(0, i) + "," + s.substring(i);
    return s;
}

const juce::StringArray kPluginBundleNames { "Sound Detox.vst3" };
const juce::StringArray kLegacyBundleNames { "Serum Finder.vst3", "Serum Finder FX.vst3" };  // replaced bundles
#if JUCE_WINDOWS
constexpr auto kClapName = "Sound Detox.clap";
constexpr auto kStandaloneName = "SoundDetox.exe";
constexpr auto kWindowsVst3Binary = "Sound Detox.vst3/Contents/x86_64-win/Sound Detox.vst3";
constexpr auto kConverterPath = "tools/flp-extract-fxp.exe";

struct PayloadStaging
{
    const juce::File directory = juce::File::getSpecialLocation(juce::File::tempDirectory)
                                     .getChildFile("SoundDetoxSetup-" + juce::Uuid().toString());
    ~PayloadStaging() { directory.deleteRecursively(); }
};
#endif

struct LibraryFolder
{
    juce::String name;
    juce::String path;
    juce::String source { "preset" };
    bool enabled { true };
    int fileCount { -1 };
};

struct InstallTargets
{
    juce::File vst3, clap, standalone;
    bool installVst3 = true;
    bool installClap = true;
    bool installStandalone = true;
};

struct DetectedEnv
{
    juce::File projectRoot;
    juce::File synthVst3;
    juce::File synthAu;
#if JUCE_MAC
    juce::String defaultVst3Dir { "/Library/Audio/Plug-Ins/VST3" };
#else
    juce::String defaultVst3Dir { "C:\\Program Files\\Common Files\\VST3" };
#endif
#if JUCE_WINDOWS
    juce::File clap, standalone;
    std::unique_ptr<PayloadStaging> payloadStaging;
    bool preserveBackend = false;
#endif
    juce::String s2Plugin;
    juce::Array<LibraryFolder> folders;
    juce::String extractError;
};

bool isRepoRoot(const juce::File& dir)
{
    return dir.getChildFile("server.py").existsAsFile()
        && dir.getChildFile("src/indexer.py").existsAsFile()
        && dir.getChildFile("models/timbre_encoder_v2.onnx").existsAsFile();
}

juce::File appDataDir()
{
    auto base = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
#if JUCE_MAC
    base = base.getChildFile("Application Support");
#endif
    return base.getChildFile("SerumFinder");
}

juce::File getStandaloneRoot()
{
#if JUCE_WINDOWS
    wchar_t buf[32768];
    const DWORD cap = (DWORD) (sizeof(buf) / sizeof(buf[0]));
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, cap);
    if (n > 0 && n < cap)
        return juce::File(juce::String(buf)).getChildFile("SerumFinder");
    return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
        .getSiblingFile("Local")
        .getChildFile("SerumFinder");
#elif JUCE_MAC
    return appDataDir();
#else
    return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
        .getChildFile("SerumFinder");
#endif
}

#if JUCE_WINDOWS
juce::File installedClap()
{
    return juce::File::getSpecialLocation(juce::File::windowsLocalAppData)
        .getChildFile("Programs/Common/CLAP").getChildFile(kClapName);
}

juce::File installedStandalone()
{
    return juce::File::getSpecialLocation(juce::File::windowsLocalAppData)
        .getChildFile("Programs/Sound Detox").getChildFile(kStandaloneName);
}

juce::File standaloneShortcut()
{
    return juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
        .getChildFile("Microsoft/Windows/Start Menu/Programs/Sound Detox.lnk");
}

bool checkWindowsAppFile(const juce::File& file, juce::String& outError)
{
    if (!file.exists())
        return true;
    if (file.isDirectory())
    {
        outError = "Expected a file, but found a folder at " + file.getFullPathName();
        return false;
    }
    const auto handle = CreateFileW(file.getFullPathName().toWideCharPointer(), GENERIC_WRITE | DELETE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
    {
        // The Force close action only knows about VST3 locks.
        outError = "Cannot access " + file.getFullPathName()
                 + ". Close Sound Detox and any DAW using it, and check folder permissions.";
        return false;
    }
    CloseHandle(handle);
    return true;
}

bool shortcutPointsTo(const juce::File& shortcut, const juce::File& exe)
{
    if (!shortcut.existsAsFile() || shortcut.isSymbolicLink())
        return false;
    // Read the stored .lnk path without asking the shell to find a replacement for a missing exe.
    const auto com = CoInitialize(nullptr);
    const auto path = shortcut.getNativeLinkedTarget();
    if (SUCCEEDED(com))
        CoUninitialize();
    return juce::File::isAbsolutePath(path) && juce::File(path) == exe;
}

bool installWindowsAppFile(const juce::File& source, const juce::File& dest, juce::String& outError)
{
    // Copy beside the destination, then replace in one operation without renaming the live file out of the way.
    juce::TemporaryFile staged(dest.getSiblingFile(dest.getFileName() + ".tmp"));
    if (!dest.getParentDirectory().createDirectory() || !source.copyFileTo(staged.getFile())
        || !MoveFileExW(staged.getFile().getFullPathName().toWideCharPointer(),
                        dest.getFullPathName().toWideCharPointer(), MOVEFILE_REPLACE_EXISTING))
    {
        outError = "Could not install " + dest.getFullPathName() + ". Close Sound Detox and any DAW using it, then retry.";
        return false;
    }
    return true;
}
#endif

InstallTargets resolveInstallTargets(const juce::File& vst3Dir, const InstallTargets* targets)
{
    if (targets != nullptr)
        return *targets;

    InstallTargets defaults;
    defaults.vst3 = vst3Dir;
#if JUCE_WINDOWS
    defaults.clap = installedClap().getParentDirectory();
    defaults.standalone = installedStandalone().getParentDirectory();
#endif
    return defaults;
}

bool validateTargetDir(const juce::File& dir, const juce::String& format, juce::String& outError)
{
    if (juce::File::isAbsolutePath(dir.getFullPathName()) && !dir.existsAsFile())
        return true;
    outError = "Choose an absolute folder path for " + format + ".";
    return false;
}

#if JUCE_WINDOWS
juce::StringArray selectedWindowsFormats(const InstallTargets& targets)
{
    juce::StringArray formats;
    if (targets.installVst3)       formats.add("VST3");
    if (targets.installClap)       formats.add("CLAP");
    if (targets.installStandalone) formats.add("Standalone");
    return formats;
}

juce::String describeWindowsFormats(const juce::StringArray& formats)
{
    const auto count = formats.size();
    return count < 2 ? formats[0] : formats.joinIntoString(", ", 0, count - 1) + " and " + formats[count - 1];
}

bool validateWindowsTargets(const InstallTargets& targets, const juce::StringArray& formats, juce::String& outError)
{
    if (formats.isEmpty())
    {
        outError = "Select at least one of VST3, CLAP or Standalone.";
        return false;
    }
    return (!targets.installVst3 || validateTargetDir(targets.vst3, "VST3", outError))
        && (!targets.installClap || validateTargetDir(targets.clap, "CLAP", outError))
        && (!targets.installStandalone || validateTargetDir(targets.standalone, "Standalone", outError));
}
#endif

juce::File getVenvPython(const juce::File& projectRoot)
{
#if JUCE_WINDOWS
    return projectRoot.getChildFile(".venv/Scripts/python.exe");
#else
    auto py3 = projectRoot.getChildFile(".venv/bin/python3");
    if (py3.existsAsFile())
        return py3;
    return projectRoot.getChildFile(".venv/bin/python");
#endif
}

#if JUCE_MAC
void fixMacBundlePermissions(const juce::File& bundleDir)
{
    auto macOsDir = bundleDir.getChildFile("Contents/MacOS");
    if (!macOsDir.isDirectory())
        return;
    for (const auto& f : macOsDir.findChildFiles(juce::File::findFiles, true))
        f.setExecutePermission(true);
}
#endif

bool extractPayloadFromZip(juce::ZipFile& zip, const juce::File& targetDir, juce::String& outError,
                           bool binariesOnly = false)
{
    juce::ignoreUnused(binariesOnly);
    if (zip.getNumEntries() <= 0)
    {
        outError = "Embedded installer payload archive is empty or corrupted.";
        return false;
    }

#if JUCE_WINDOWS
    if (zip.getIndexOfFileName(kWindowsVst3Binary) < 0 || zip.getIndexOfFileName(kClapName) < 0
        || zip.getIndexOfFileName(kStandaloneName) < 0)
    {
        outError = "Embedded installer payload is missing the VST3, CLAP or standalone app.";
        return false;
    }
#endif

    juce::String embeddedVersion;
    const int verIdx = zip.getIndexOfFileName("payload_version.txt");
    if (verIdx >= 0)
    {
        if (std::unique_ptr<juce::InputStream> s(zip.createStreamForEntry(verIdx)); s != nullptr)
            embeddedVersion = s->readEntireStreamAsString().trim();
    }

    bool zipHasAu = false;
    for (int i = 0; i < zip.getNumEntries(); ++i)
    {
        if (const auto* e = zip.getEntry(i); e != nullptr && e->filename.startsWith("Sound Detox.component/"))
        {
            zipHasAu = true;
            break;
        }
    }

#if JUCE_WINDOWS
    const bool keepConverter = targetDir.getChildFile(kConverterPath).exists();
#endif
    const auto installedVersionFile = targetDir.getChildFile("payload_version.txt");
    const bool alreadyUpToDate = embeddedVersion.isNotEmpty()
        && installedVersionFile.existsAsFile()
        && installedVersionFile.loadFileAsString().trim() == embeddedVersion
        && isRepoRoot(targetDir)
        && (zip.getIndexOfFileName("tools/flp-extract-fxp.exe") < 0
            || targetDir.getChildFile("tools/flp-extract-fxp.exe").existsAsFile())
        && targetDir.getChildFile("Sound Detox.vst3").isDirectory()
#if JUCE_WINDOWS
        && targetDir.getChildFile(kWindowsVst3Binary).existsAsFile()
        && targetDir.getChildFile(kClapName).existsAsFile()
        && targetDir.getChildFile(kStandaloneName).existsAsFile()
#endif
        && (!zipHasAu || targetDir.getChildFile("Sound Detox.component").isDirectory());
    if (alreadyUpToDate)
    {
#if JUCE_MAC
        fixMacBundlePermissions(targetDir.getChildFile("Sound Detox.vst3"));
        if (zipHasAu)
            fixMacBundlePermissions(targetDir.getChildFile("Sound Detox.component"));
#endif
        return true;
    }

    if (!targetDir.createDirectory())
    {
        outError = "Could not create standalone folder: " + targetDir.getFullPathName();
        return false;
    }

    // Stage binaries separately so an interrupted unpack never deletes an existing one.
    auto stageDir = targetDir.getChildFile(".payload_stage");
    if (stageDir.exists())
        stageDir.deleteRecursively();
    if (!stageDir.createDirectory())
    {
        outError = "Could not create staging folder in " + targetDir.getFullPathName();
        return false;
    }

    for (int i = 0; i < zip.getNumEntries(); ++i)
    {
        if (i == verIdx)
            continue;  // written last only after everything else succeeded
        const auto* entry = zip.getEntry(i);
        const bool isStagedBinary = entry != nullptr
            && (entry->filename.startsWith("Sound Detox.vst3/")
                || entry->filename.startsWith("Sound Detox.vst3\\")
                || entry->filename.startsWith("Sound Detox.component/")
                || entry->filename.startsWith("Sound Detox.component\\")
#if JUCE_WINDOWS
                || entry->filename == kClapName || entry->filename == kStandaloneName
#endif
            );
#if JUCE_WINDOWS
        if (entry == nullptr || (binariesOnly && !isStagedBinary)
            || (keepConverter && entry->filename.startsWith("tools/flp-extract-fxp")))
            continue;
        // Do not replace a converter created between the check above and extraction.
        const bool overwrite = entry->filename != kConverterPath;
#else
        const bool overwrite = true;
#endif
        const auto resUnpack = zip.uncompressEntry(i, isStagedBinary ? stageDir : targetDir, overwrite);
        if (resUnpack.failed())
        {
            stageDir.deleteRecursively();
            outError = "Failed to extract installer files ("
                + (entry != nullptr ? entry->filename : juce::String(i)) + "): " + resUnpack.getErrorMessage();
            return false;
        }
    }

    auto swapStagedBundle = [&](const juce::String& bundleName) -> bool {
        auto staged = stageDir.getChildFile(bundleName);
        if (!staged.exists())
            return true;
#if JUCE_MAC
        fixMacBundlePermissions(staged);
#endif
        auto live = targetDir.getChildFile(bundleName);
        auto bak = targetDir.getChildFile(bundleName + ".__bak");
        if (bak.exists())
            bak.deleteRecursively();
        const bool hadOld = live.exists();
        if (hadOld && !live.moveFileTo(bak))
        {
            outError = "Could not replace " + live.getFullPathName() + " (file may be in use).";
            return false;
        }
        if (!staged.moveFileTo(live))
        {
            if (hadOld)
                bak.moveFileTo(live);
            outError = "Could not finalize extracted bundle " + bundleName + " in " + targetDir.getFullPathName();
            return false;
        }
        if (bak.exists())
            bak.deleteRecursively();
        return true;
    };

    if (!swapStagedBundle("Sound Detox.vst3") || !swapStagedBundle("Sound Detox.component")
#if JUCE_WINDOWS
        || !swapStagedBundle(kClapName) || !swapStagedBundle(kStandaloneName)
#endif
       )
    {
        stageDir.deleteRecursively();
        return false;
    }
    stageDir.deleteRecursively();

#if JUCE_WINDOWS
    if (binariesOnly)
        return true;
#endif
    if (verIdx >= 0)
    {
        const auto resVer = zip.uncompressEntry(verIdx, targetDir, true);
        if (resVer.failed())
        {
            outError = "Failed to write payload version marker: " + resVer.getErrorMessage();
            return false;
        }
    }
    return true;
}

#if JUCE_WINDOWS
HRSRC findWindowsPayload()
{
    return FindResourceW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(101), MAKEINTRESOURCEW(10)); // RT_RCDATA
}
#endif

bool extractEmbeddedPayloadIfNeeded(const juce::File& targetDir, juce::String& outError, bool binariesOnly = false)
{
    juce::ignoreUnused(binariesOnly);
#if JUCE_WINDOWS
    HMODULE mod = GetModuleHandleW(nullptr);
    HRSRC res = findWindowsPayload();
    if (res == nullptr)
        return false;
    const DWORD size = SizeofResource(mod, res);
    HGLOBAL loaded = LoadResource(mod, res);
    const void* raw = (loaded != nullptr) ? LockResource(loaded) : nullptr;
    if (raw == nullptr || size == 0)
    {
        outError = "Embedded installer payload resource could not be loaded.";
        return false;
    }

    juce::MemoryInputStream memStream(raw, (size_t) size, false);
    juce::ZipFile zip(memStream);
    return extractPayloadFromZip(zip, targetDir, outError, binariesOnly);
#elif JUCE_MAC
    auto resZip = juce::File::getSpecialLocation(juce::File::currentExecutableFile)
                      .getParentDirectory()
                      .getSiblingFile("Resources")
                      .getChildFile("payload.zip");
    if (!resZip.existsAsFile())
        return false;
    juce::ZipFile zip(resZip);
    return extractPayloadFromZip(zip, targetDir, outError);
#else
    juce::ignoreUnused(targetDir, outError);
    return false;
#endif
}

juce::File findNearbyProjectRoot()
{
    auto dir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
    for (int i = 0; i < 8; ++i)
    {
        if (isRepoRoot(dir))
            return dir;
        auto parent = dir.getParentDirectory();
        if (parent == dir)
            break;
        dir = parent;
    }
    auto cwd = juce::File::getCurrentWorkingDirectory();
    return isRepoRoot(cwd) ? cwd : juce::File();
}

juce::File resolveConfigPath(const juce::File& projectRoot, const juce::String& path)
{
    if (path.startsWith("~/") || path.startsWith("~\\"))
        return juce::File::getSpecialLocation(juce::File::userHomeDirectory).getChildFile(path.substring(2));
    return projectRoot.getChildFile(path);
}

#if JUCE_WINDOWS
juce::File findPreservableBackend()
{
    const auto discovery = juce::JSON::parse(appDataDir().getChildFile("backend.json"));
    if (!discovery.isObject())
        return {};

    const auto absoluteFile = [](const juce::var& value) {
        const auto path = value.toString();
        return juce::File::isAbsolutePath(path) ? juce::File(path) : juce::File();
    };
    const auto root = absoluteFile(discovery["project_root"]);
    if (!root.isDirectory() || !isRepoRoot(root))
        return {};

    const auto python = absoluteFile(discovery["python_exe"]);
    const auto windowless = discovery["pythonw_exe"].toString();
    const auto server = absoluteFile(discovery["server_script"]);
    const auto port = static_cast<int>(discovery["port"]);
    if (server != root.getChildFile("server.py") || python != getVenvPython(root)
        || !python.existsAsFile() || (windowless.isNotEmpty() && !absoluteFile(discovery["pythonw_exe"]).existsAsFile())
        || !root.getChildFile("index_library.py").existsAsFile() || !root.getChildFile("config.py").existsAsFile()
        || discovery["host"].toString().trim().isEmpty() || port < 1 || port > 65535)
        return {};

    const auto config = juce::JSON::parse(root.getChildFile("config.json"));
    if (!config.isObject())
        return {};

    const auto indexOverride = juce::SystemStats::getEnvironmentVariable("SERUM_INDEX_DIR", {}).trim();
    const auto configuredIndex = config["index_dir"].toString().trim();
    const auto indexDir = resolveConfigPath(root, indexOverride.isNotEmpty() ? indexOverride
                                                : configuredIndex.isNotEmpty() ? configuredIndex : "data/index");
    // Check the persistent database without opening SQLite (which can recover or create sidecars).
    juce::FileInputStream db(indexDir.getChildFile("presets.db"));
    constexpr char sqliteHeader[] = "SQLite format 3";
    char header[sizeof(sqliteHeader)] {};
    if (!db.openedOk() || db.getTotalLength() < 100 || db.read(header, (int) sizeof(header)) != (int) sizeof(header)
        || std::memcmp(header, sqliteHeader, sizeof(header)) != 0)
        return {};
    return root;
}
#endif

bool isSerum2Plugin(const juce::File& file)
{
    return file.exists() && file.getFileName().equalsIgnoreCase("Serum2.vst3");
}

// Count candidates, not successful decodes or renders. Keep extensions in sync with src/indexer.py.
void countLibraryFiles(LibraryFolder& f, const juce::File& dir)
{
    f.fileCount = -1;
    if (!f.enabled || !dir.isDirectory())
        return;

    const auto counts = sd::scanLibraryFolder(dir);
    f.fileCount = f.source == "sample" ? counts.samples : counts.presets;
}

juce::File findDocsSubdir(const juce::String& relative)
{
    auto docs = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile(relative);
    if (docs.isDirectory())
        return docs;
    auto od = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                  .getChildFile("OneDrive").getChildFile("Documents").getChildFile(relative);
    return od.isDirectory() ? od : juce::File();
}

DetectedEnv detectEnvironment(bool requireExistingBackend = false)
{
    DetectedEnv env;
    const auto nearbyRoot = findNearbyProjectRoot();
    auto binaryRoot = nearbyRoot;
#if JUCE_WINDOWS
    bool embeddedBinaries = false;
    env.projectRoot = findPreservableBackend();
    env.preserveBackend = env.projectRoot.isDirectory();
    if (requireExistingBackend && !env.preserveBackend)
    {
        env.extractError = "Upgrade requires an existing backend with a valid discovery file, config, Python and index.";
        return env;
    }
#else
    juce::ignoreUnused(requireExistingBackend);
#endif
    if (env.projectRoot == juce::File())
        env.projectRoot = nearbyRoot;
    if (env.projectRoot == juce::File())
    {
        env.projectRoot = getStandaloneRoot();
        binaryRoot = env.projectRoot;
#if JUCE_WINDOWS
        embeddedBinaries = extractEmbeddedPayloadIfNeeded(binaryRoot, env.extractError);
#else
        extractEmbeddedPayloadIfNeeded(binaryRoot, env.extractError);
#endif
    }
#if JUCE_WINDOWS
    else if (findWindowsPayload() != nullptr)
    {
        // A release EXE has its own binaries even when discovery points at a checkout
        // with older builds, or when that checkout happens to be the working directory.
        env.payloadStaging = std::make_unique<PayloadStaging>();
        binaryRoot = env.payloadStaging->directory;
        embeddedBinaries = extractEmbeddedPayloadIfNeeded(binaryRoot, env.extractError, true);
    }
    else if (binaryRoot == juce::File())
    {
        env.extractError = "No embedded app payload or local build found next to the installer or in its working directory.";
        return env;
    }
#endif

    auto localDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
#if JUCE_MAC
    for (const auto& c : { env.projectRoot.getChildFile("plugin/build-macos/SerumFinder_artefacts/Release/VST3/Sound Detox.vst3"),
                           env.projectRoot.getChildFile("plugin/build-macos/SerumFinder_artefacts/VST3/Sound Detox.vst3"),
                           env.projectRoot.getChildFile("plugin/build/SerumFinder_artefacts/Release/VST3/Sound Detox.vst3"),
                           env.projectRoot.getChildFile("Sound Detox.vst3"),
                           localDir.getChildFile("Sound Detox.vst3") })
        if (c.exists()) { env.synthVst3 = c; break; }

    for (const auto& c : { env.projectRoot.getChildFile("plugin/build-macos/SerumFinder_artefacts/Release/AU/Sound Detox.component"),
                           env.projectRoot.getChildFile("plugin/build-macos/SerumFinder_artefacts/AU/Sound Detox.component"),
                           env.projectRoot.getChildFile("plugin/build/SerumFinder_artefacts/Release/AU/Sound Detox.component"),
                           env.projectRoot.getChildFile("Sound Detox.component"),
                           localDir.getChildFile("Sound Detox.component") })
        if (c.exists()) { env.synthAu = c; break; }

    const juce::File sysPlugs("/Library/Audio/Plug-Ins");
    const juce::File usrPlugs = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                                    .getChildFile("Library/Audio/Plug-Ins");
    env.defaultVst3Dir = sysPlugs.getChildFile("VST3").getFullPathName();


    for (const auto& c : { sysPlugs.getChildFile("VST3/Serum2.vst3"),
                           sysPlugs.getChildFile("VST3/Xfer/Serum2.vst3"),
                           usrPlugs.getChildFile("VST3/Serum2.vst3"),
                           usrPlugs.getChildFile("VST3/Xfer/Serum2.vst3") })
        if (c.exists()) { env.s2Plugin = c.getFullPathName(); break; }

    const juce::File sysPresets("/Library/Audio/Presets/Xfer Records");
    const juce::File usrPresets = juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                                      .getChildFile("Library/Audio/Presets/Xfer Records");
    for (const auto& d : { sysPresets.getChildFile("Serum 2 Presets/Presets"),
                           usrPresets.getChildFile("Serum 2 Presets/Presets"),
                           findDocsSubdir("Xfer/Serum 2 Presets/Presets") })
        if (d.isDirectory())
        {
            env.folders.add({ "Serum 2 Presets", d.getFullPathName() });
            break;
        }
#else
    auto synthInBuild = binaryRoot.getChildFile("plugin/build/SerumFinder_artefacts/Release/VST3/Sound Detox.vst3");
    auto synthInRoot = binaryRoot.getChildFile("Sound Detox.vst3");
    auto synthInLocal = localDir.getChildFile("Sound Detox.vst3");
    env.synthVst3 = synthInBuild.exists() ? synthInBuild
                  : (synthInRoot.exists() ? synthInRoot : synthInLocal);

#if JUCE_WINDOWS
    const auto artefacts = synthInBuild.getParentDirectory().getParentDirectory();
    const auto clapInBuild = artefacts.getChildFile("CLAP").getChildFile(kClapName);
    const auto standaloneInBuild = artefacts.getChildFile("Standalone").getChildFile(kStandaloneName);
    if (embeddedBinaries)
        env.synthVst3 = synthInRoot;
    env.clap = !embeddedBinaries && clapInBuild.existsAsFile() ? clapInBuild : binaryRoot.getChildFile(kClapName);
    env.standalone = !embeddedBinaries && standaloneInBuild.existsAsFile() ? standaloneInBuild : binaryRoot.getChildFile(kStandaloneName);
#endif

    auto progFiles = juce::File::getSpecialLocation(juce::File::globalApplicationsDirectory);
    auto commonVst3 = progFiles.getChildFile("Common Files").getChildFile("VST3");
    if (commonVst3.exists())
        env.defaultVst3Dir = commonVst3.getFullPathName();


    for (const auto& c : { commonVst3.getChildFile("Serum2.vst3"), commonVst3.getChildFile("Xfer/Serum2.vst3") })
        if (c.exists()) { env.s2Plugin = c.getFullPathName(); break; }

    if (auto d = findDocsSubdir("Xfer/Serum 2 Presets/Presets"); d.isDirectory())
        env.folders.add({ "Serum 2 Presets", d.getFullPathName() });
#endif
    return env;
}

// Settings from an earlier install win over auto-detection, so re-running setup keeps the user's folders.
void mergeExistingConfig(DetectedEnv& env)
{
    auto v = juce::JSON::parse(env.projectRoot.getChildFile("config.json"));
    auto* obj = v.getDynamicObject();
    if (obj == nullptr)
        return;
    if (obj->hasProperty("serum2_plugin_path"))
    {
        auto path = obj->getProperty("serum2_plugin_path").toString().trim();
        env.s2Plugin = path.isEmpty() ? juce::String() : resolveConfigPath(env.projectRoot, path).getFullPathName();
    }
    if (auto* libs = obj->getProperty("preset_libraries").getArray())
    {
        env.folders.clear();
        for (const auto& lib : *libs)
        {
            if (!lib.isObject())
                continue;
            LibraryFolder f;
            f.name = lib["name"].toString();
            f.source = lib.getProperty("source", "preset").toString().trim().toLowerCase();
            f.path = lib["path"].toString();
            f.enabled = (bool) lib.getProperty("enabled", true);
            if (f.path.trim().isNotEmpty() && (f.source == "preset" || f.source == "sample"))
                env.folders.add(f);
        }
    }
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
    auto sfDir = appDataDir();
    if (!sfDir.createDirectory())
    {
        outError = "Failed to create " + sfDir.getFullPathName();
        return false;
    }
    auto pyExe = getVenvPython(projectRoot);
#if JUCE_WINDOWS
    auto pywExe = projectRoot.getChildFile(".venv").getChildFile("Scripts").getChildFile("pythonw.exe");
    if (!pywExe.existsAsFile())
        pywExe = pyExe;
#else
    auto pywExe = pyExe;
#endif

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

bool writeProjectConfig(const juce::File& projectRoot, const juce::String& s2Plugin,
                        const juce::Array<LibraryFolder>& folders, juce::String& outError)
{
    auto cfgFile = projectRoot.getChildFile("config.json");
    juce::var existing;
    if (cfgFile.existsAsFile())
    {
        existing = juce::JSON::parse(cfgFile);
        if (existing.getDynamicObject() == nullptr)
        {
            outError = "Cannot read " + cfgFile.getFullPathName() + ". Fix the config before reinstalling.";
            return false;
        }
    }
    else
    {
        existing = juce::var(new juce::DynamicObject());
    }
    auto* obj = existing.getDynamicObject();

    obj->removeProperty("serum1_plugin_path"); // Drop the obsolete setting when upgrading.
    obj->setProperty("serum2_plugin_path", s2Plugin.trim());
    juce::Array<juce::var> libs;
    for (const auto& f : folders)
    {
        auto* l = new juce::DynamicObject();
        l->setProperty("name", f.name.isNotEmpty() ? f.name : resolveConfigPath(projectRoot, f.path.trim()).getFileName());
        l->setProperty("source", f.source);
        l->setProperty("synth", "serum2");
        l->setProperty("path", f.path);
        l->setProperty("enabled", f.enabled);
        libs.add(juce::var(l));
    }
    obj->setProperty("preset_libraries", libs);

    if (!cfgFile.replaceWithText(juce::JSON::toString(existing, false)))
    {
        outError = "Failed to write " + cfgFile.getFullPathName();
        return false;
    }
    return true;
}

#if JUCE_WINDOWS
juce::String escapeBatchPath(const juce::String& path)
{
    return path.replace("%", "%%");
}

bool runElevatedBatchScript(const juce::String& batchBody, juce::String& outError)
{
    auto batFile = juce::File::getSpecialLocation(juce::File::tempDirectory)
                       .getChildFile("serum_finder_install_" + juce::String(juce::Time::getMillisecondCounter()) + ".bat");
    // Switch cmd.exe to UTF-8 (65001) so non-ASCII user profiles/paths work on non-English Windows (e.g. CP866).
    if (!batFile.replaceWithText("@echo off\r\nchcp 65001 >nul\r\n" + batchBody + "\r\n"))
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
    sei.lpParameters = params.toWideCharPointer();
    sei.nShow = SW_HIDE;

    if (!ShellExecuteExW(&sei))
    {
        const DWORD err = GetLastError();
        batFile.deleteFile();
        outError = (err == ERROR_CANCELLED) ? "The administrator prompt was cancelled." : ("UAC launch failed (code " + juce::String((int) err) + ").");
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
    if (exitCode == 2)
    {
        outError = "Sound Detox.vst3 is in use. Please close your DAW and try again.";
        return false;
    }
    if (exitCode != 0)
    {
        outError = "Elevated operation exited with code " + juce::String((int) exitCode);
        return false;
    }
    return true;
}

juce::StringArray collectPythonExecutables(const juce::File& projectRoot)
{
    juce::StringArray paths;
    auto addIfExists = [&paths](const juce::File& f) {
        if (f.existsAsFile())
            paths.addIfNotAlreadyThere(f.getFullPathName(), true);
    };

    auto venv = projectRoot.getChildFile(".venv");
    addIfExists(venv.getChildFile("Scripts/python.exe"));
    addIfExists(venv.getChildFile("Scripts/pythonw.exe"));

    auto cfg = venv.getChildFile("pyvenv.cfg");
    if (cfg.existsAsFile())
    {
        juce::StringArray lines;
        cfg.readLines(lines);
        for (const auto& line : lines)
        {
            if (line.trimStart().startsWithIgnoreCase("home"))
            {
                auto homeDir = juce::File(line.fromFirstOccurrenceOf("=", false, false).trim());
                if (homeDir.isDirectory())
                {
                    addIfExists(homeDir.getChildFile("python.exe"));
                    addIfExists(homeDir.getChildFile("pythonw.exe"));
                }
                break;
            }
        }
    }
    return paths;
}

juce::String buildDefenderCfaBatchLine(const juce::File& projectRoot)
{
    const auto exes = collectPythonExecutables(projectRoot);
    if (exes.isEmpty())
        return {};
    juce::StringArray quoted;
    for (const auto& exe : exes)
    {
        auto escaped = escapeBatchPath(exe.replace("'", "''"));
        quoted.add("'" + escaped + "'");
    }
    return "powershell -NoProfile -ExecutionPolicy Bypass -Command \""
           "$pref = Get-MpPreference -ErrorAction SilentlyContinue; "
           "if ($pref -and $pref.EnableControlledFolderAccess -gt 0) { "
           "foreach ($p in @(" + quoted.joinIntoString(",") + ")) { "
           "Add-MpPreference -ControlledFolderAccessAllowedApplications $p -ErrorAction SilentlyContinue } }\" >nul 2>&1 || ver >nul\r\n";
}
#endif

#if JUCE_MAC
juce::String shellSingleQuote(const juce::String& s)
{
    return "'" + s.replace("'", "'\\''") + "'";
}

juce::String escapeAppleScript(const juce::String& s)
{
    return s.replace("\\", "\\\\").replace("\"", "\\\"");
}

bool runElevatedShellScript(const juce::String& scriptBody, juce::String& outError)
{
    auto shFile = juce::File::getSpecialLocation(juce::File::tempDirectory)
                      .getChildFile("serum_finder_install_" + juce::String(juce::Time::getMillisecondCounter()) + ".sh");
    if (!shFile.replaceWithText("#!/bin/sh\nset -e\n" + scriptBody + "\n", false, false, "\n"))
    {
        outError = "Failed to write temporary installer shell script.";
        return false;
    }

    const juce::String shellCmd = "/bin/sh " + shellSingleQuote(shFile.getFullPathName());
    const juce::String osaScript = "do shell script \"" + escapeAppleScript(shellCmd) + "\" with administrator privileges";

    juce::ChildProcess cp;
    if (!cp.start(juce::StringArray { "/usr/bin/osascript", "-e", osaScript },
                  juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr))
    {
        shFile.deleteFile();
        outError = "Failed to launch macOS administrator prompt.";
        return false;
    }

    const double deadline = juce::Time::getMillisecondCounterHiRes() + 120000.0;
    while (!cp.waitForProcessToFinish(50))
    {
        if (juce::Time::getMillisecondCounterHiRes() > deadline)
        {
            cp.kill();
            shFile.deleteFile();
            outError = "Administrator prompt timed out.";
            return false;
        }
    }

    const auto output = cp.readAllProcessOutput().trim();
    const auto code = cp.getExitCode();
    shFile.deleteFile();
    if (code != 0)
    {
        if (output.containsIgnoreCase("User canceled") || output.contains("-128"))
            outError = "The administrator prompt was cancelled.";
        else
            outError = output.isNotEmpty() ? output : ("Administrator command failed (exit code " + juce::String((int) code) + ").");
        return false;
    }
    return true;
}

juce::File resolveAuDirForVst3Dir(const juce::File& targetVst3Dir)
{
    const auto path = targetVst3Dir.getFullPathName();
    if (path.startsWith("/Library/Audio/Plug-Ins"))
        return juce::File("/Library/Audio/Plug-Ins/Components");
    return juce::File::getSpecialLocation(juce::File::userHomeDirectory)
        .getChildFile("Library/Audio/Plug-Ins/Components");
}

bool runToolSync(const juce::StringArray& args, juce::String& outOutput, int timeoutMs = 30000)
{
    juce::ChildProcess cp;
    if (!cp.start(args, juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr))
        return false;
    const double deadline = juce::Time::getMillisecondCounterHiRes() + (double) timeoutMs;
    while (!cp.waitForProcessToFinish(25))
    {
        if (juce::Time::getMillisecondCounterHiRes() > deadline)
        {
            cp.kill();
            outOutput = "Command timed out.";
            return false;
        }
    }
    outOutput = cp.readAllProcessOutput().trim();
    return cp.getExitCode() == 0;
}
#endif

struct LockingProcess
{
    juce::uint32 pid = 0;
    juce::String name;
};

juce::Array<LockingProcess> findLockingProcesses(const juce::File& targetVst3Dir, bool* completed = nullptr)
{
    if (completed != nullptr)
        *completed = false;
    juce::Array<LockingProcess> result;
#if JUCE_WINDOWS
    juce::StringArray filePaths;
    auto collectFiles = [&](const juce::String& name) {
        auto bundle = targetVst3Dir.getChildFile(name);
        if (!bundle.exists())
            return;
        if (bundle.isDirectory())
        {
            for (const auto& f : bundle.findChildFiles(juce::File::findFiles, true))
                filePaths.add(f.getFullPathName());
        }
        else
        {
            filePaths.add(bundle.getFullPathName());
        }
    };
    for (const auto& n : kPluginBundleNames)
        collectFiles(n);
    for (const auto& n : kLegacyBundleNames)
        collectFiles(n);
    if (filePaths.isEmpty())
    {
        if (completed != nullptr)
            *completed = true;
        return result;
    }

    DWORD session = 0;
    WCHAR sessionKey[CCH_RM_SESSION_KEY + 1] = {};
    if (RmStartSession(&session, 0, sessionKey) != ERROR_SUCCESS)
        return result;

    std::vector<std::wstring> wideStorage;
    std::vector<LPCWSTR> widePtrs;
    wideStorage.reserve((size_t) filePaths.size());
    widePtrs.reserve((size_t) filePaths.size());
    for (const auto& p : filePaths)
    {
        wideStorage.emplace_back(p.toWideCharPointer());
        widePtrs.push_back(wideStorage.back().c_str());
    }

    if (RmRegisterResources(session, (UINT) widePtrs.size(), widePtrs.data(), 0, nullptr, 0, nullptr) == ERROR_SUCCESS)
    {
        UINT needed = 0, count = 0;
        DWORD reasons = RmRebootReasonNone;
        const DWORD rc = RmGetList(session, &needed, &count, nullptr, &reasons);
        if (rc == ERROR_SUCCESS && completed != nullptr)
            *completed = true;
        if (rc == ERROR_MORE_DATA && needed > 0)
        {
            std::vector<RM_PROCESS_INFO> infos(needed);
            count = needed;
            if (RmGetList(session, &needed, &count, infos.data(), &reasons) == ERROR_SUCCESS)
            {
                if (completed != nullptr)
                    *completed = true;
                const DWORD selfPid = GetCurrentProcessId();
                for (UINT i = 0; i < count; ++i)
                {
                    const auto& pi = infos[i];
                    const DWORD pid = pi.Process.dwProcessId;
                    if (pid == 0 || pid == selfPid || pi.ApplicationType == RmCritical)
                        continue;
                    juce::String appName = juce::String(pi.strAppName).trim();
                    if (appName.isEmpty())
                        appName = "PID " + juce::String((int) pid);
                    if (appName.equalsIgnoreCase("Windows Explorer") || appName.equalsIgnoreCase("explorer.exe"))
                        continue;
                    bool seen = false;
                    for (const auto& existing : result)
                        if (existing.pid == (juce::uint32) pid) { seen = true; break; }
                    if (!seen)
                        result.add({ (juce::uint32) pid, appName });
                }
            }
        }
    }
    RmEndSession(session);
#else
    juce::ignoreUnused(targetVst3Dir);
#endif
    return result;
}

juce::String formatInUseMessage(const juce::File& targetVst3Dir)
{
    const auto procs = findLockingProcesses(targetVst3Dir);
    if (!procs.isEmpty())
    {
        juce::StringArray names;
        for (const auto& p : procs)
            names.addIfNotAlreadyThere(p.name, true);
        return "Sound Detox.vst3 is in use by " + names.joinIntoString(", ") + ". Close it or click Force close.";
    }
    return "Sound Detox.vst3 is in use. Close your DAW or click Force close.";
}

bool forceCloseLockingProcesses(const juce::File& targetVst3Dir, const juce::File& projectRoot, juce::String& outSummary)
{
#if JUCE_WINDOWS
    juce::StringArray closedNames;
    juce::Array<juce::uint32> needElevatedPids;

    // 1. Terminate processes reported by Windows Restart Manager as holding Sound Detox.vst3
    const auto locking = findLockingProcesses(targetVst3Dir);
    for (const auto& lp : locking)
    {
        HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, (DWORD) lp.pid);
        if (h != nullptr)
        {
            if (TerminateProcess(h, 1))
            {
                WaitForSingleObject(h, 3000);
                closedNames.addIfNotAlreadyThere(lp.name, true);
            }
            CloseHandle(h);
        }
        else if (GetLastError() == ERROR_ACCESS_DENIED)
        {
            needElevatedPids.add(lp.pid);
            closedNames.addIfNotAlreadyThere(lp.name, true);
        }
    }

    // 2. Also stop any lingering Sound Detox backend/indexer Python processes for this install
    {
        const auto rootEsc = projectRoot.getFullPathName().replace("'", "''");
        const juce::String ps =
            "$root = '" + rootEsc + "'; "
            "$killed = @(); "
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" -ErrorAction SilentlyContinue | "
            "ForEach-Object { "
            "  $cl = $_.CommandLine; "
            "  if ($cl -and ($cl -like '*server.py*' -or $cl -like '*index_library.py*' -or $cl -like '*render_worker*') "
            "      -and ($cl -like ('*' + $root + '*') -or $cl -like '*SerumFinder*' -or $cl -like '*serum-finder*')) { "
            "    try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop; $killed += $_.Name } catch {} "
            "  } "
            "}; "
            "if ($killed.Count -gt 0) { ($killed | Select-Object -Unique) -join ',' }";
        juce::ChildProcess cp;
        if (cp.start(juce::StringArray { "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps },
                     juce::ChildProcess::wantStdOut))
        {
            const double deadline = juce::Time::getMillisecondCounterHiRes() + 8000.0;
            while (!cp.waitForProcessToFinish(50))
            {
                if (juce::Time::getMillisecondCounterHiRes() > deadline)
                {
                    cp.kill();
                    break;
                }
            }
            auto out = cp.readAllProcessOutput().trim();
            if (out.isNotEmpty())
            {
                juce::StringArray pyNames;
                pyNames.addTokens(out, ",", "");
                for (const auto& n : pyNames)
                    if (n.trim().isNotEmpty())
                        closedNames.addIfNotAlreadyThere(n.trim(), true);
            }
        }
    }

    // 3. If a locking DAW process was elevated, kill it via one elevated taskkill call
    if (!needElevatedPids.isEmpty())
    {
        juce::String bat;
        for (auto pid : needElevatedPids)
            bat << "taskkill /F /PID " << juce::String((int) pid) << " >nul 2>&1\r\n";
        bat << "ver >nul\r\n";
        juce::String elevErr;
        if (!runElevatedBatchScript(bat, elevErr))
        {
            outSummary = "Could not force-close elevated process: " + elevErr;
            return false;
        }
    }

    juce::Thread::sleep(350);
    if (!closedNames.isEmpty())
    {
        outSummary = "Closed " + closedNames.joinIntoString(", ") + ". Click Install to continue.";
        return true;
    }
    outSummary = "No locking process found. Click Install to try again.";
    return true;
#elif JUCE_MAC
    juce::ignoreUnused(targetVst3Dir);
    const auto rootPath = projectRoot.getFullPathName();
    juce::String out;
    runToolSync({ "/usr/bin/pkill", "-f", rootPath + "/(server|index_library)\\.py" }, out, 5000);
    runToolSync({ "/usr/bin/pkill", "-f", "src\\.render_worker" }, out, 5000);
    outSummary = "Stopped background Sound Detox services. Click Install to continue.";
    return true;
#else
    juce::ignoreUnused(targetVst3Dir, projectRoot);
    outSummary = "Force close is only available on Windows.";
    return false;
#endif
}

// Removes `names` from targetDir and copies `sources` into it, elevating only when needed.
bool syncBundles(const juce::File& targetDir, const juce::Array<juce::File>& sources, const juce::StringArray& removeNames,
                 juce::String& outError, const juce::String& extraElevatedCommands = {}, bool* outInUse = nullptr,
                 bool allowElevation = true)
{
    juce::ignoreUnused(allowElevation);
    if (outInUse != nullptr)
        *outInUse = false;

#if JUCE_WINDOWS
    if (isDirectoryDirectlyWritable(targetDir))
    {
        for (const auto& n : removeNames)
        {
            auto f = targetDir.getChildFile(n);
            if (!f.exists())
                continue;
            // Rename first so a DAW-locked DLL fails atomically without half-deleting the bundle.
            auto tmpRm = targetDir.getChildFile(n + ".__sf_rm");
            if (tmpRm.exists())
                tmpRm.deleteRecursively();
            if (!f.moveFileTo(tmpRm))
            {
                if (outInUse != nullptr)
                    *outInUse = true;
                outError = formatInUseMessage(targetDir);
                return false;
            }
            if (!tmpRm.deleteRecursively() || tmpRm.exists())
            {
                if (outInUse != nullptr)
                    *outInUse = true;
                outError = formatInUseMessage(targetDir);
                return false;
            }
        }
        for (const auto& src : sources)
            if (!src.copyDirectoryTo(targetDir.getChildFile(src.getFileName())))
            {
                outError = "Failed to copy " + src.getFileName() + " to " + targetDir.getFullPathName();
                return false;
            }
        if (extraElevatedCommands.isNotEmpty())
        {
            juce::String ignoredErr;
            runElevatedBatchScript(extraElevatedCommands, ignoredErr);
        }
        return true;
    }

    if (!allowElevation)
    {
        outError = "Upgrade cannot write to " + targetDir.getFullPathName() + ". Run with sufficient permissions.";
        return false;
    }

    juce::String bat;
    const auto targetEsc = escapeBatchPath(targetDir.getFullPathName());
    bat << "if not exist \"" << targetEsc << "\" mkdir \"" << targetEsc << "\" || exit /b 1\r\n";
    for (const auto& n : removeNames)
    {
        const auto dst = escapeBatchPath(targetDir.getChildFile(n).getFullPathName());
        const auto tmpName = escapeBatchPath(n + ".__sf_rm");
        const auto tmpDst = dst + ".__sf_rm";
        // Clear +S/+H/+R first because cmd.exe's `ren` refuses to see System-attributed VST3 icon folders.
        // Restore +S if `ren` fails (DAW holds DLL open) so nothing is damaged and exit 2 signals "in use".
        bat << "if exist \"" << tmpDst << "\" attrib -s -h -r \"" << tmpDst << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << tmpDst << "\" rmdir /s /q \"" << tmpDst << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << tmpDst << "\" del /f /q \"" << tmpDst << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << dst << "\" attrib -s -h -r \"" << dst << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << dst << "\" ren \"" << dst << "\" \"" << tmpName << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << dst << "\" attrib +s \"" << dst << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << dst << "\" exit /b 2\r\n";
        bat << "if exist \"" << tmpDst << "\" rmdir /s /q \"" << tmpDst << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << tmpDst << "\" del /f /q \"" << tmpDst << "\" >nul 2>&1\r\n";
        bat << "if exist \"" << tmpDst << "\" exit /b 2\r\n";
    }
    for (const auto& src : sources)
        bat << "xcopy \"" << escapeBatchPath(src.getFullPathName()) << "\" \""
            << escapeBatchPath(targetDir.getChildFile(src.getFileName()).getFullPathName())
            << "\\\" /E /I /H /Y >nul || exit /b 1\r\n";
    if (extraElevatedCommands.isNotEmpty())
        bat << extraElevatedCommands;
    const bool ok = runElevatedBatchScript(bat, outError);
    if (!ok && outError.containsIgnoreCase("in use"))
    {
        if (outInUse != nullptr)
            *outInUse = true;
        outError = formatInUseMessage(targetDir);
    }
    return ok;
#elif JUCE_MAC
    juce::ignoreUnused(extraElevatedCommands);
    if (isDirectoryDirectlyWritable(targetDir))
    {
        for (const auto& n : removeNames)
        {
            auto f = targetDir.getChildFile(n);
            if (f.exists() && !f.deleteRecursively())
            {
                outError = "Failed to remove " + f.getFullPathName();
                return false;
            }
        }
        for (const auto& src : sources)
        {
            auto dst = targetDir.getChildFile(src.getFileName());
            juce::String out;
            if (!runToolSync({ "/usr/bin/ditto", src.getFullPathName(), dst.getFullPathName() }, out, 30000))
            {
                outError = "Failed to copy " + src.getFileName() + " to " + targetDir.getFullPathName()
                           + (out.isNotEmpty() ? (": " + out) : juce::String());
                return false;
            }
            juce::String ignored;
            runToolSync({ "/usr/bin/xattr", "-dr", "com.apple.quarantine", dst.getFullPathName() }, ignored, 10000);
        }
        return true;
    }

    juce::String sh;
    const auto targetQ = shellSingleQuote(targetDir.getFullPathName());
    sh << "mkdir -p " << targetQ << "\n";
    for (const auto& n : removeNames)
        sh << "rm -rf " << shellSingleQuote(targetDir.getChildFile(n).getFullPathName()) << "\n";
    for (const auto& src : sources)
    {
        const auto dstQ = shellSingleQuote(targetDir.getChildFile(src.getFileName()).getFullPathName());
        sh << "/usr/bin/ditto " << shellSingleQuote(src.getFullPathName()) << " " << dstQ << "\n";
        sh << "/bin/chmod -R a+rX " << dstQ << "\n";
        sh << "/usr/bin/xattr -dr com.apple.quarantine " << dstQ << " >/dev/null 2>&1 || true\n";
    }
    return runElevatedShellScript(sh, outError);
#else
    juce::ignoreUnused(targetDir, sources, removeNames, extraElevatedCommands);
    outError = "Bundle installation is only implemented on Windows and macOS.";
    return false;
#endif
}

bool performInstall(const DetectedEnv& env, const juce::File& defaultVst3Dir,
                    const juce::String& s2Plugin, const juce::Array<LibraryFolder>& folders, juce::String& outMessage,
                    bool allowDefenderCfa = true, bool* outInUse = nullptr,
                    bool setupChanged = false, bool upgradeOnly = false, const InstallTargets* targets = nullptr)
{
    juce::ignoreUnused(setupChanged, upgradeOnly);
    if (outInUse != nullptr)
        *outInUse = false;
    if (env.extractError.isNotEmpty())
    {
        outMessage = env.extractError;
        return false;
    }
    const auto selected = resolveInstallTargets(defaultVst3Dir, targets);
    const auto& targetVst3Dir = selected.vst3;
#if JUCE_WINDOWS
    const auto formats = selectedWindowsFormats(selected);
    if (!validateWindowsTargets(selected, formats, outMessage))
        return false;
    const auto clap = selected.installClap ? selected.clap.getChildFile(kClapName) : juce::File();
    const auto standalone = selected.installStandalone ? selected.standalone.getChildFile(kStandaloneName) : juce::File();
    if (env.preserveBackend && findPreservableBackend() != env.projectRoot)
    {
        outMessage = "The existing backend changed or is no longer available. Restart Setup and check your backend.";
        return false;
    }
    if (upgradeOnly && (!env.preserveBackend || !selected.installVst3
                         || !targetVst3Dir.getChildFile(kPluginBundleNames[0]).exists()))
    {
        outMessage = "Upgrade requires an existing Sound Detox VST3 at " + targetVst3Dir.getFullPathName();
        return false;
    }
    // Check the bundle contents, not just the presence of the source directory.
    if (selected.installVst3 && !env.synthVst3.getChildFile("Contents/x86_64-win/Sound Detox.vst3").existsAsFile())
#else
    if (selected.installVst3 && !env.synthVst3.exists())
#endif
    {
        outMessage = "Plugin build not found: " + env.synthVst3.getFullPathName();
        return false;
    }
#if JUCE_WINDOWS
    if (selected.installVst3 && env.synthVst3 == targetVst3Dir.getChildFile(env.synthVst3.getFileName()))
    {
        outMessage = "The install destination contains the source VST3 bundle. Choose a different destination.";
        return false;
    }
    const auto checkApp = [&](const juce::File& source, const juce::File& dest) {
        if (!source.existsAsFile())
        {
            outMessage = "Build file not found: " + source.getFullPathName();
            return false;
        }
        if (source == dest)
        {
            outMessage = "The install destination contains the source file " + source.getFullPathName()
                       + ". Choose a different destination.";
            return false;
        }
        return checkWindowsAppFile(dest, outMessage);
    };
    if ((selected.installClap && !checkApp(env.clap, clap))
        || (selected.installStandalone && !checkApp(env.standalone, standalone)))
        return false;
    bool lockCheckCompleted = false;
    if (selected.installVst3 && !findLockingProcesses(targetVst3Dir, &lockCheckCompleted).isEmpty())
    {
        if (outInUse != nullptr)
            *outInUse = true;
        outMessage = upgradeOnly ? juce::String("Sound Detox.vst3 is in use. Close the DAW and retry.")
                                 : formatInUseMessage(targetVst3Dir);
        return false;
    }
    if (upgradeOnly && !lockCheckCompleted)
    {
        outMessage = "Could not check whether Sound Detox.vst3 is in use; no apps were updated.";
        return false;
    }
#elif JUCE_MAC
    const bool haveAu = env.synthAu.exists();
    if (!selected.installVst3 && !haveAu)
    {
        outMessage = "Select VST3 to install Sound Detox.";
        return false;
    }
    if (!validateTargetDir(targetVst3Dir, "VST3", outMessage))
        return false;
#else
    juce::ignoreUnused(targetVst3Dir);
#endif

    juce::String err;
    if (
#if JUCE_WINDOWS
        !env.preserveBackend &&
#endif
        (!writeBackendDiscovery(env.projectRoot, err) ||
         (env.projectRoot.getChildFile("server.py").existsAsFile() &&
          !writeProjectConfig(env.projectRoot, s2Plugin, folders, err))))
    {
        outMessage = err;
        return false;
    }

    juce::StringArray removeNames(kPluginBundleNames);
    removeNames.addArray(kLegacyBundleNames);
#if JUCE_WINDOWS
    const juce::String cfaCmd = allowDefenderCfa && !upgradeOnly && (!env.preserveBackend || setupChanged)
        ? buildDefenderCfaBatchLine(env.projectRoot) : juce::String();
    if (selected.installVst3)
    {
        if (!syncBundles(targetVst3Dir, { env.synthVst3 }, removeNames, err, cfaCmd, outInUse, !upgradeOnly))
        {
            outMessage = err;
            return false;
        }
        for (const auto& n : kPluginBundleNames)
            if (!targetVst3Dir.getChildFile(n).exists())
            {
                outMessage = "Verification failed: " + targetVst3Dir.getChildFile(n).getFullPathName() + " not found after install.";
                return false;
            }
    }
    else if (cfaCmd.isNotEmpty())
    {
        juce::String ignored;
        runElevatedBatchScript(cfaCmd, ignored);
    }
    if (selected.installClap && !installWindowsAppFile(env.clap, clap, outMessage))
        return false;
    if (selected.installStandalone)
    {
        if (!installWindowsAppFile(env.standalone, standalone, outMessage))
            return false;
        const auto shortcut = standaloneShortcut();
        if (!shortcut.getParentDirectory().createDirectory() || !standalone.createShortcut("Sound Detox", shortcut))
        {
            outMessage = "Could not create the Start menu shortcut at " + shortcut.getFullPathName();
            return false;
        }
    }
    if (env.preserveBackend && setupChanged && !writeProjectConfig(env.projectRoot, s2Plugin, folders, outMessage))
        return false;
    outMessage = describeWindowsFormats(formats) + " installed";
    if (env.preserveBackend && !setupChanged)
        outMessage += "; existing backend, library settings and index kept";
    return true;
#elif JUCE_MAC
    juce::ignoreUnused(allowDefenderCfa);
    const auto auDir = resolveAuDirForVst3Dir(targetVst3Dir);
    const bool vst3Writable = !selected.installVst3 || isDirectoryDirectlyWritable(targetVst3Dir);
    const bool auWritable = !haveAu || isDirectoryDirectlyWritable(auDir);

    if (vst3Writable && auWritable)
    {
        if (selected.installVst3 && !syncBundles(targetVst3Dir, { env.synthVst3 }, removeNames, err, {}, outInUse))
        {
            outMessage = err;
            return false;
        }
        if (haveAu && !syncBundles(auDir, { env.synthAu }, { "Sound Detox.component", "Serum Finder.component" }, err, {}, outInUse))
        {
            outMessage = err;
            return false;
        }
    }
    else
    {
        juce::String sh;
        if (selected.installVst3)
        {
            sh << "mkdir -p " << shellSingleQuote(targetVst3Dir.getFullPathName()) << "\n";
            for (const auto& n : removeNames)
                sh << "rm -rf " << shellSingleQuote(targetVst3Dir.getChildFile(n).getFullPathName()) << "\n";
            const auto dstVst3 = targetVst3Dir.getChildFile(env.synthVst3.getFileName()).getFullPathName();
            sh << "/usr/bin/ditto " << shellSingleQuote(env.synthVst3.getFullPathName()) << " " << shellSingleQuote(dstVst3) << "\n";
            sh << "/bin/chmod -R a+rX " << shellSingleQuote(dstVst3) << "\n";
            sh << "/usr/bin/xattr -dr com.apple.quarantine " << shellSingleQuote(dstVst3) << " >/dev/null 2>&1 || true\n";
        }
        if (haveAu)
        {
            sh << "mkdir -p " << shellSingleQuote(auDir.getFullPathName()) << "\n";
            const auto dstAu = auDir.getChildFile(env.synthAu.getFileName()).getFullPathName();
            sh << "rm -rf " << shellSingleQuote(dstAu) << " "
               << shellSingleQuote(auDir.getChildFile("Serum Finder.component").getFullPathName()) << "\n";
            sh << "/usr/bin/ditto " << shellSingleQuote(env.synthAu.getFullPathName()) << " " << shellSingleQuote(dstAu) << "\n";
            sh << "/bin/chmod -R a+rX " << shellSingleQuote(dstAu) << "\n";
            sh << "/usr/bin/xattr -dr com.apple.quarantine " << shellSingleQuote(dstAu) << " >/dev/null 2>&1 || true\n";
        }
        if (!runElevatedShellScript(sh, err))
        {
            outMessage = err;
            return false;
        }
    }

    for (const auto& n : kPluginBundleNames)
        if (selected.installVst3 && !targetVst3Dir.getChildFile(n).exists())
        {
            outMessage = "Verification failed: " + targetVst3Dir.getChildFile(n).getFullPathName() + " not found after install.";
            return false;
        }
    if (haveAu && !auDir.getChildFile("Sound Detox.component").exists())
    {
        outMessage = "Verification failed: " + auDir.getChildFile("Sound Detox.component").getFullPathName() + " not found after install.";
        return false;
    }
    outMessage = !selected.installVst3 ? ("Installed AU to " + auDir.getFullPathName())
        : haveAu ? ("Installed VST3 to " + targetVst3Dir.getFullPathName() + " and AU to " + auDir.getFullPathName())
                 : ("Installed to " + targetVst3Dir.getFullPathName());
    return true;
#else
    juce::ignoreUnused(allowDefenderCfa);
    outMessage = "Install is only supported on Windows and macOS.";
    return false;
#endif
}

bool performUninstall(const juce::File& defaultVst3Dir, juce::String& outMessage, bool* outInUse = nullptr,
                      const InstallTargets* targets = nullptr)
{
    if (outInUse != nullptr)
        *outInUse = false;
    const auto selected = resolveInstallTargets(defaultVst3Dir, targets);
    const auto& targetVst3Dir = selected.vst3;
    juce::StringArray names(kPluginBundleNames);
    names.addArray(kLegacyBundleNames);
#if JUCE_MAC
    if (!validateTargetDir(targetVst3Dir, "VST3", outMessage))
        return false;
    const auto auDir = resolveAuDirForVst3Dir(targetVst3Dir);
    const auto auBundle = auDir.getChildFile("Sound Detox.component");
    const bool removeAu = auBundle.exists();
    if (!selected.installVst3 && !removeAu)
    {
        outMessage = "Select VST3 to uninstall Sound Detox.";
        return false;
    }
    const bool vst3Writable = !selected.installVst3 || isDirectoryDirectlyWritable(targetVst3Dir);
    const bool auWritable = !removeAu || isDirectoryDirectlyWritable(auDir);

    if (vst3Writable && auWritable)
    {
        if (selected.installVst3 && !syncBundles(targetVst3Dir, {}, names, outMessage, {}, outInUse))
            return false;
        if (removeAu && !syncBundles(auDir, {}, { "Sound Detox.component" }, outMessage, {}, outInUse))
            return false;
    }
    else
    {
        juce::String sh;
        if (selected.installVst3)
            for (const auto& n : names)
                sh << "rm -rf " << shellSingleQuote(targetVst3Dir.getChildFile(n).getFullPathName()) << "\n";
        if (removeAu)
            sh << "rm -rf " << shellSingleQuote(auBundle.getFullPathName()) << "\n";
        if (!runElevatedShellScript(sh, outMessage))
            return false;
    }
    for (const auto& n : names)
        if (selected.installVst3 && targetVst3Dir.getChildFile(n).exists())
        {
            outMessage = "Failed to remove " + targetVst3Dir.getChildFile(n).getFullPathName() + ".";
            return false;
        }
    if (auBundle.exists())
    {
        outMessage = "Failed to remove " + auBundle.getFullPathName() + ".";
        return false;
    }
    outMessage = "Sound Detox was removed from "
                 + (selected.installVst3 ? targetVst3Dir.getFullPathName() : auDir.getFullPathName())
                 + (selected.installVst3 && removeAu ? (" and " + auDir.getFullPathName()) : juce::String()) + ".";
    return true;
#elif JUCE_WINDOWS
    const auto formats = selectedWindowsFormats(selected);
    if (!validateWindowsTargets(selected, formats, outMessage))
        return false;
    const auto clap = selected.installClap ? selected.clap.getChildFile(kClapName) : juce::File();
    const auto standalone = selected.installStandalone ? selected.standalone.getChildFile(kStandaloneName) : juce::File();
    if ((selected.installClap && !checkWindowsAppFile(clap, outMessage))
        || (selected.installStandalone && !checkWindowsAppFile(standalone, outMessage)))
        return false;

    const auto bundleExists = [&] (const juce::String& name) { return targetVst3Dir.getChildFile(name).exists(); };
    if (selected.installVst3 && std::any_of(names.begin(), names.end(), bundleExists))
    {
        if (!findLockingProcesses(targetVst3Dir).isEmpty())
        {
            if (outInUse != nullptr)
                *outInUse = true;
            outMessage = formatInUseMessage(targetVst3Dir);
            return false;
        }
        if (!syncBundles(targetVst3Dir, {}, names, outMessage, {}, outInUse))
            return false;
        if (std::any_of(names.begin(), names.end(), bundleExists))
        {
            if (outInUse != nullptr)
                *outInUse = true;
            outMessage = formatInUseMessage(targetVst3Dir);
            return false;
        }
    }

    const auto removeApp = [&] (const juce::File& file) {
        if (!file.isDirectory() && file.deleteFile())
            return true;
        outMessage = "Could not remove " + file.getFullPathName() + ". Close Sound Detox and any DAW using it.";
        return false;
    };
    if (selected.installClap && !removeApp(clap))
        return false;
    if (selected.installStandalone)
    {
        if (!removeApp(standalone))
            return false;
        const auto shortcut = standaloneShortcut();
        if (shortcutPointsTo(shortcut, standalone) && !removeApp(shortcut))
            return false;
    }
    outMessage = "Sound Detox " + describeWindowsFormats(formats)
                 + (formats.size() == 1 ? " was removed." : " were removed.") + " Your library settings were kept.";
    return true;
#else
    return syncBundles(targetVst3Dir, {}, names, outMessage, {}, outInUse);
#endif
}

// Runs `python index_library.py --json-progress` and reports parsed progress lines.
// Indexing is resumable, so stopping (or closing the installer) loses at most the presets in flight.
class IndexRunner : public juce::Thread
{
public:
    struct Progress
    {
        int total = 0, indexed = 0, rendered = 0, failed = 0, pending = 0;
        juce::String current, log;
        bool done = false;
    };

    // Both are called on the indexer thread; the owner hops to the message thread itself.
    std::function<void(const Progress&)> onProgress;
    std::function<void(bool ok, bool paused, const juce::String& message, const Progress& last)> onFinished;

    explicit IndexRunner(juce::File root) : juce::Thread("SerumFinderIndexer"), projectRoot(std::move(root)) {}
    ~IndexRunner() override
    {
        requestStop();
        stopThread(5000);
    }

    // Non-blocking: safe to call on the message thread. Killing the indexer unblocks the reader
    // (readProcessOutput waits for data or process exit), so run() then reports "paused" through
    // onFinished. On Windows ChildProcess::kill() is just TerminateProcess, so it doesn't race the
    // reader; the lock only covers process.start() vs kill().
    void requestStop()
    {
        signalThreadShouldExit();
        const juce::ScopedLock sl(processLock);
        if (started)
            process.kill();
    }

    void run() override
    {
        Progress last;
        auto pyExe = getVenvPython(projectRoot);
        auto script = projectRoot.getChildFile("index_library.py");
        if (!pyExe.existsAsFile() || !script.existsAsFile())
        {
            finish(false, false, "Python environment not found: " + pyExe.getFullPathName(), last);
            return;
        }
        {
            const juce::ScopedLock sl(processLock);
            if (threadShouldExit())
            {
                finish(false, true, "Paused", last);
                return;
            }
            started = process.start(juce::StringArray { pyExe.getFullPathName(), "-u", script.getFullPathName(), "--json-progress" },
                                    juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr);
        }
        if (!started)
        {
            finish(false, false, "Failed to start the indexer.", last);
            return;
        }

        // Accumulate raw UTF-8 bytes until '\n' so multi-byte characters (e.g. Cyrillic paths) are never split.
        std::string rawPending;
        juce::String lastErrorLine;
        auto handleLine = [&](const juce::String& line) {
            if (line.isEmpty())
                return;
            auto v = juce::JSON::parse(line);
            if (!v.isObject())
            {
                if (!line.contains("%|"))
                    lastErrorLine = line.substring(0, 240);
                return;
            }
            auto pick = [&v](const char* key, int fallback) { return v.hasProperty(key) ? (int) v[key] : fallback; };
            last.total = pick("total", last.total);
            last.indexed = pick("indexed", last.indexed);
            last.rendered = pick("rendered", last.rendered);
            last.failed = pick("failed", last.failed);
            last.pending = pick("pending", last.pending);
            if (v.hasProperty("current_preset"))
                last.current = v["current_preset"].toString();
            if (v.hasProperty("log"))
                last.log = v["log"].toString();
            last.done = (bool) v.getProperty("done", false);
            if (onProgress)
                onProgress(last);
        };

        // JUCE's Windows readProcessOutput() blocks until the whole buffer is filled (or the process
        // exits), so read a byte at a time on Windows: progress lines then arrive as soon as they're printed.
#if JUCE_WINDOWS
        char buf[1];
#else
        char buf[256];
#endif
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
            rawPending.append(buf, (size_t) n);
            size_t nl;
            while ((nl = rawPending.find('\n')) != std::string::npos)
            {
                auto line = juce::String::fromUTF8(rawPending.data(), (int) nl).trim();
                rawPending.erase(0, nl + 1);
                handleLine(line);
            }
        }
        if (!rawPending.empty())
        {
            auto tail = juce::String::fromUTF8(rawPending.data(), (int) rawPending.size()).trim();
            if (tail.isNotEmpty())
                handleLine(tail);
        }

        if (threadShouldExit())
        {
            process.kill();
            finish(false, true, "Paused", last);
            return;
        }
        const auto code = process.getExitCode();
        if (last.done && code == 0)
            finish(true, false, "Done", last);
        else
        {
            const auto detail = last.log.isNotEmpty() ? last.log : lastErrorLine;
            finish(false, false,
                   "The indexer stopped unexpectedly (exit code " + juce::String((int) code) + ")."
                       + (detail.isNotEmpty() ? (" " + detail) : juce::String()),
                   last);
        }
    }

private:
    void finish(bool ok, bool paused, const juce::String& message, const Progress& last)
    {
        if (onFinished)
            onFinished(ok, paused, message, last);
    }

    juce::File projectRoot;
    juce::ChildProcess process;
    juce::CriticalSection processLock;
    bool started = false;
};

const sf::Palette& paletteOf(const juce::Component& c)
{
    static const sf::Palette fallback = sf::makeDarkPalette();
    if (auto* lf = dynamic_cast<sf::LookAndFeel*>(&c.getLookAndFeel()))
        return lf->palette();
    return fallback;
}

void styleButton(juce::Button& b, const juce::String& role) { b.getProperties().set(sf::kRole, role); }

void drawPane(juce::Graphics& g, juce::Rectangle<int> r, juce::Colour fill, juce::Colour line)
{
    g.setColour(fill);
    g.fillRect(r);
    g.setColour(line);
    g.drawRect(r, 1);
}

void drawStatusStrip(juce::Graphics& g, const sf::Palette& p, juce::Rectangle<int> r, juce::Colour status)
{
    drawPane(g, r, p.surface, p.border);
    g.setColour(status);
    g.fillRect(r.removeFromLeft(2));
}

void drawCheck(juce::Graphics& g, juce::Rectangle<int> r, juce::Colour colour, float size)
{
    const auto c = r.toFloat().getCentre();
    juce::Path tick;
    tick.startNewSubPath(c.x - size * 0.55f, c.y);
    tick.lineTo(c.x - size * 0.15f, c.y + size * 0.4f);
    tick.lineTo(c.x + size * 0.6f, c.y - size * 0.45f);
    g.setColour(colour);
    g.strokePath(tick, juce::PathStrokeType(size * 0.19f));
}

// One "label: path  [Change]" line with a found / missing dot.
class PathRow : public juce::Component
{
public:
    std::function<void()> onChange;

    PathRow(const juce::String& title, bool folder) : isFolder(folder)
    {
        caption = title;
        styleButton(changeBtn, sf::kGhost);
        changeBtn.onClick = [this] { if (onChange) onChange(); };
        addAndMakeVisible(changeBtn);
    }

    void setPath(const juce::String& p)
    {
        path = p.trim();
        repaint();
    }
    const juce::String& getPath() const { return path; }

    void enableSelection(std::function<void()> changed)
    {
        selected.setButtonText(caption);
        selected.setToggleState(true, juce::dontSendNotification);
        selected.onClick = [this, changed = std::move(changed)] {
            changeBtn.setEnabled(isSelected());
            repaint();
            changed();
        };
        addAndMakeVisible(selected);
    }

    bool isSelected() const { return !selected.isVisible() || selected.getToggleState(); }

    void paint(juce::Graphics& g) override
    {
        const auto& p = paletteOf(*this);
        auto r = getLocalBounds().withTrimmedRight(changeBtn.getWidth() + 10);
        const bool ok = path.isNotEmpty() && (isFolder ? juce::File(path).isDirectory() : juce::File(path).exists());
        if (selected.isVisible())
            r.removeFromLeft(126);
        else
        {
            g.setColour(ok ? p.success : p.warning);
            g.fillRect(r.getX(), r.getCentreY() - 3, 6, 6);
            r.removeFromLeft(16);
            g.setColour(p.text);
            g.setFont(sf::font(14.0f, true));
            g.drawText(caption, r.removeFromLeft(110), juce::Justification::centredLeft);
        }
        auto field = r.reduced(0, 3);
        drawPane(g, field, p.surfaceAlt, p.border);
        r = field.reduced(8, 0);
        g.setColour(!isSelected() ? p.faint : (ok || selected.isVisible()) ? p.muted : p.warning);
        g.setFont(sf::font(13.0f));
        g.drawText(ok || selected.isVisible() ? path : (path.isEmpty() ? "Not found - click Change" : "Missing: " + path), r,
                   juce::Justification::centredLeft, true);
    }

    void resized() override
    {
        changeBtn.setBounds(getLocalBounds().removeFromRight(84).reduced(0, 3));
        selected.setBounds(getLocalBounds().withWidth(122));
    }

private:
    juce::String caption, path;
    bool isFolder;
    juce::TextButton changeBtn { "Change" };
    juce::ToggleButton selected;
};

class SetupPage;

// The backend stores source settings separately; the setup list shows one physical folder.
struct FolderSummary
{
    juce::String name;
    juce::String path;
    juce::File resolvedPath;
    juce::String samples;
    juce::String presets;
};

class FolderRow : public juce::Component
{
public:
    std::function<void()> onRemove;

    FolderRow()
    {
        styleButton(removeBtn, sf::kLink);
        removeBtn.setTooltip("Remove this folder and both types of results from the library; files stay on disk");
        removeBtn.onClick = [this] { if (auto remove = onRemove) remove(); };
        addAndMakeVisible(removeBtn);
    }

    void setFolder(const FolderSummary& summary)
    {
        folder = summary;
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        const auto& p = paletteOf(*this);
        auto row = getLocalBounds().reduced(1, 0);
        g.setColour(p.surfaceAlt);
        g.fillRect(row);
        g.setColour(p.border);
        g.fillRect(row.removeFromBottom(1));

        const auto y = row.getCentreY();
        g.setColour(p.secondary);
        g.fillRect(15, y - 9, 8, 1);
        g.fillRect(15, y - 8, 1, 3);
        g.drawRect(15, y - 5, 23, 13, 1);

        auto r = getLocalBounds().reduced(12, 4).withTrimmedLeft(40).withTrimmedRight(40);
        auto countArea = r.removeFromRight(200);
        const bool exists = folder.resolvedPath.isDirectory();
        g.setColour(p.text);
        g.setFont(sf::font(14.0f, true));
        g.drawText(folder.name.isNotEmpty() ? folder.name : folder.resolvedPath.getFileName(),
                   r.removeFromTop(r.getHeight() / 2), juce::Justification::bottomLeft, true);
        g.setColour(exists ? p.muted : p.warning);
        g.setFont(sf::font(12.0f));
        g.drawText(exists ? folder.path : "Folder not found: " + folder.path, r, juce::Justification::topLeft, true);

        g.setColour(p.muted);
        if (folder.samples.isNotEmpty() && folder.presets.isNotEmpty())
        {
            g.drawText(folder.samples, countArea.removeFromTop(countArea.getHeight() / 2), juce::Justification::bottomRight);
            g.drawText(folder.presets, countArea, juce::Justification::topRight);
        }
        else
        {
            g.drawText(folder.samples.isNotEmpty() ? folder.samples : folder.presets,
                       countArea, juce::Justification::centredRight);
        }
    }

    void resized() override { removeBtn.setBounds(getLocalBounds().reduced(10, 9).removeFromRight(30)); }

private:
    FolderSummary folder;
    juce::TextButton removeBtn { u8("\xc3\x97") };
};

class Stepper : public juce::Component
{
public:
    void setStep(int s)
    {
        step = s;
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        const auto& p = paletteOf(*this);
        const juce::StringArray names { "Setup", "Install & index", "Done" };
        auto r = getLocalBounds();
        for (int i = 0; i < names.size(); ++i)
        {
            auto tab = r.removeFromLeft(r.getWidth() / (names.size() - i));
            const bool done = i < step, active = i == step;
            g.setColour(p.border);
            g.fillRect(tab.removeFromRight(1));
            g.setColour(active ? p.accent : p.border);
            g.fillRect(tab.removeFromBottom(1));
            g.setColour(active ? p.surface : p.bg);
            g.fillRect(tab);

            auto row = tab.reduced(14, 0);
            const auto badge = row.removeFromLeft(24).withSizeKeepingCentre(24, 22);
            const auto signal = done ? p.secondary : active ? p.accent : p.muted;
            drawPane(g, badge, p.surfaceAlt, done || active ? signal : p.border);
            if (done)
                drawCheck(g, badge, signal, 10.0f);
            else
            {
                g.setColour(signal);
                g.setFont(sf::font(12.0f, true));
                g.drawText(juce::String(i + 1).paddedLeft('0', 2), badge, juce::Justification::centred);
            }
            g.setColour(active ? p.text : p.muted);
            g.setFont(sf::font(14.0f, active));
            g.drawText(names[i], row.withTrimmedLeft(10), juce::Justification::centredLeft, true);
        }
    }

private:
    int step = 0;
};

void drawSectionTitle(juce::Graphics& g, const sf::Palette& p, juce::Rectangle<int> r, const juce::String& title,
                      const juce::String& hint = {})
{
    g.setColour(p.text);
    g.setFont(sf::font(15.0f, true));
    g.drawText(title, r, juce::Justification::centredLeft);
    if (hint.isNotEmpty())
    {
        g.setColour(p.muted);
        g.setFont(sf::font(13.0f));
        g.drawText(hint, r.withTrimmedLeft(juce::roundToInt(juce::GlyphArrangement::getStringWidth(sf::font(15.0f, true), title)) + 12), juce::Justification::centredLeft, true);
    }
}

// Checks / prepares the Python side the plugin needs (.venv with requirements.txt).
// Modes: Check (is the venv importable?), Setup (create venv + pip install),
// InstallPython (winget, per-user Python 3.12; no admin needed).
class PythonEnvJob : public juce::Thread
{
public:
    enum class Mode { Check, Setup, InstallPython };
    enum class State { Unknown, Ready, NeedsSetup, NoPython, Failed };

    std::function<void(const juce::String& line)> onLine;  // indexer thread
    std::function<void(State state, const juce::String& basePython, const juce::String& message)> onDone;  // indexer thread

    PythonEnvJob(juce::File root, Mode m) : juce::Thread("SerumFinderPythonEnv"), projectRoot(std::move(root)), mode(m) {}
    ~PythonEnvJob() override
    {
        // Kill the active child process first so blocking readProcessOutput() unblocks immediately.
        signalThreadShouldExit();
        killActiveProcess();
        stopThread(4000);
    }

    juce::File venvPython() const { return getVenvPython(projectRoot); }

    void run() override
    {
        if (mode == Mode::InstallPython)
        {
#if JUCE_WINDOWS
            emit("Installing Python 3.12 with winget (this can take a few minutes)...");
            const int code = runStreaming({ "winget", "install", "-e", "--id", "Python.Python.3.12", "--scope", "user",
                                            "--accept-package-agreements", "--accept-source-agreements", "--disable-interactivity" });
            if (threadShouldExit())
                return;
            if (code != 0 && findBasePython().isEmpty())
            {
                done(State::NoPython, {}, "winget could not install Python (exit code " + juce::String(code) +
                                              "). Download it from python.org, then press Check again.");
                return;
            }
            // fall through to Setup with the freshly installed Python
#elif JUCE_MAC
            juce::File brew;
            for (const auto& candidate : { "/opt/homebrew/bin/brew", "/usr/local/bin/brew" })
                if (juce::File(candidate).existsAsFile()) { brew = juce::File(candidate); break; }
            if (!brew.existsAsFile())
            {
                done(State::NoPython, {}, "Homebrew not found. Download Python 3.12 from python.org, then press Check again.");
                return;
            }
            emit("Installing Python 3.12 with Homebrew (this can take a few minutes)...");
            const int code = runStreaming({ brew.getFullPathName(), "install", "python@3.12" });
            if (threadShouldExit())
                return;
            if (code != 0 && findBasePython().isEmpty())
            {
                done(State::NoPython, {}, "Homebrew could not install Python (exit code " + juce::String(code) +
                                              "). Download it from python.org, then press Check again.");
                return;
            }
            // fall through to Setup with the freshly installed Python
#else
            done(State::NoPython, {}, "Install Python 3.10+ from your package manager or python.org, then press Check again.");
            return;
#endif
        }

        if (mode == Mode::Check)
        {
            if (venvPython().existsAsFile() && depsImport())
            {
                done(State::Ready, {}, "Python environment is ready.");
                return;
            }
            const auto base = findBasePython();
            done(base.isEmpty() ? State::NoPython : State::NeedsSetup, base,
                 base.isEmpty() ? "Python 3.10+ is required and was not found."
                                : "Python found. Sound Detox's components still need to be installed.");
            return;
        }

        // Setup
        auto base = findBasePython();
        const auto venvDir = projectRoot.getChildFile(".venv");
        // Verify pip is intact too: an interrupted venv creation can leave python.exe without ensurepip.
        const bool needCreate = !venvPython().existsAsFile() || !venvHasPip();
        if (threadShouldExit())
            return;
        if (needCreate)
        {
            if (base.isEmpty())
            {
                done(State::NoPython, {}, "Python 3.10+ is required and was not found.");
                return;
            }
            emit("Creating Python environment...");
            juce::StringArray venvCmd { base, "-m", "venv" };
            if (venvDir.exists())
                venvCmd.add("--clear");
            venvCmd.add(venvDir.getFullPathName());
            int venvRc = runStreaming(venvCmd);
            if (venvRc != 0 && !threadShouldExit() && venvDir.exists())
            {
                venvDir.deleteRecursively();
                venvRc = runStreaming({ base, "-m", "venv", venvDir.getFullPathName() });
            }
            if (venvRc != 0 || threadShouldExit())
            {
                done(State::Failed, base, "Could not create the Python environment.");
                return;
            }
        }
        emit("Installing components (numpy, librosa, torch, DawDreamer...). First time can take 5-15 minutes.");
        const int code = runStreaming({ venvPython().getFullPathName(), "-m", "pip", "install", "--disable-pip-version-check",
                                        "-r", projectRoot.getChildFile("requirements.txt").getFullPathName() });
        if (threadShouldExit())
            return;
        const auto pipLastLine = lastLine;  // depsImport() emits its own status line
        if (code != 0)
        {
            done(State::Failed, base, "Installing components failed: " + pipLastLine);
            return;
        }
        if (!depsImport())
        {
            done(State::Failed, base, "Components installed, but Python cannot import them. Last pip output: " + pipLastLine);
            return;
        }
        done(State::Ready, base, "Python environment is ready.");
    }

private:
    void killActiveProcess()
    {
        std::shared_ptr<juce::ChildProcess> p;
        {
            const juce::ScopedLock sl(processLock);
            p = activeProc;
        }
        if (p != nullptr)
            p->kill();
    }

    void emit(const juce::String& line)
    {
        lastLine = line;
        if (onLine)
            onLine(line);
    }

    void done(State s, const juce::String& base, const juce::String& msg)
    {
        if (onDone && !threadShouldExit())
            onDone(s, base, msg);
    }

    int runStreaming(const juce::StringArray& cmd)
    {
        auto p = std::make_shared<juce::ChildProcess>();
        {
            const juce::ScopedLock sl(processLock);
            if (threadShouldExit())
                return -1;
            if (!p->start(cmd, juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr))
                return -1;
            activeProc = p;
        }
        struct ActiveGuard
        {
            juce::CriticalSection& lock;
            std::shared_ptr<juce::ChildProcess>& slot;
            ~ActiveGuard()
            {
                const juce::ScopedLock sl(lock);
                slot.reset();
            }
        } guard { processLock, activeProc };

        // Read 1 byte at a time on Windows into a raw UTF-8 byte buffer so lines appear immediately
        // (JUCE's Windows readProcessOutput blocks until the full buffer fills) without splitting UTF-8.
        std::string rawPending;
#if JUCE_WINDOWS
        char buf[1];
#else
        char buf[256];
#endif
        while (!threadShouldExit())
        {
            const int n = p->readProcessOutput(buf, (int) sizeof(buf));
            if (n <= 0)
            {
                if (!p->isRunning())
                    break;
                wait(50);
                continue;
            }
            rawPending.append(buf, (size_t) n);
            size_t nl;
            while ((nl = rawPending.find_first_of("\r\n")) != std::string::npos)
            {
                auto line = juce::String::fromUTF8(rawPending.data(), (int) nl).trim();
                rawPending.erase(0, nl + 1);
                if (line.length() > 2)
                    emit(line.substring(0, 140));
            }
        }
        if (!rawPending.empty() && !threadShouldExit())
        {
            auto tail = juce::String::fromUTF8(rawPending.data(), (int) rawPending.size()).trim();
            if (tail.length() > 2)
                emit(tail.substring(0, 140));
        }
        if (threadShouldExit())
        {
            p->kill();
            return -1;
        }
        return (int) p->getExitCode();
    }

    juce::String captureOutput(const juce::StringArray& cmd, int timeoutMs)
    {
        auto p = std::make_shared<juce::ChildProcess>();
        {
            const juce::ScopedLock sl(processLock);
            if (threadShouldExit())
                return {};
            if (!p->start(cmd, juce::ChildProcess::wantStdOut))
                return {};
            activeProc = p;
        }
        struct ActiveGuard
        {
            juce::CriticalSection& lock;
            std::shared_ptr<juce::ChildProcess>& slot;
            ~ActiveGuard()
            {
                const juce::ScopedLock sl(lock);
                slot.reset();
            }
        } guard { processLock, activeProc };

        // Commands run through captureOutput print only a single short line (<100 bytes), so waiting
        // on process exit enforces timeoutMs and threadShouldExit() reliably even if a child hangs
        // without printing anything (unlike readProcessOutput, which blocks until the buffer fills).
        const double deadlineMs = juce::Time::getMillisecondCounterHiRes() + (double) timeoutMs;
        while (!p->waitForProcessToFinish(50))
        {
            if (threadShouldExit() || juce::Time::getMillisecondCounterHiRes() > deadlineMs)
            {
                p->kill();
                return {};
            }
        }
        if (threadShouldExit())
            return {};
        const auto text = p->readAllProcessOutput().trim();
        return p->getExitCode() == 0 ? text : juce::String();
    }

    bool venvHasPip()
    {
        return captureOutput({ venvPython().getFullPathName(), "-m", "pip", "--version" }, 20000).isNotEmpty();
    }

    bool depsImport()
    {
        emit("Checking Python components...");
        return captureOutput({ venvPython().getFullPathName(), "-c",
                               "import numpy, librosa, soundfile, torch, transformers, onnxruntime, dawdreamer, pedalboard, fastapi, uvicorn, "
                               "serum2_preset_loader, dotenv, multipart; print('ok')" },
                             120000)
                   .endsWith("ok");
    }

    // A real Python >= 3.10 (not the Microsoft Store stub / macOS CLT prompt stub), as an absolute path.
    juce::String findBasePython()
    {
        const auto probe = "import sys; print(sys.executable if sys.version_info >= (3, 10) else '')";
#if JUCE_WINDOWS
        for (const auto& cmd : { juce::StringArray { "py", "-3", "-c", probe }, juce::StringArray { "python", "-c", probe } })
        {
            auto out = captureOutput(cmd, 15000);
            if (out.isNotEmpty() && juce::File(out).existsAsFile() && !out.containsIgnoreCase("WindowsApps"))
                return out;
        }
        auto programs = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                            .getParentDirectory().getChildFile("Local/Programs/Python");
        // Newest first, and only 3.10+ (Python38 / Python39 folders do not qualify)
        auto dirs = programs.findChildFiles(juce::File::findDirectories, false, "Python3*");
        std::sort(dirs.begin(), dirs.end(), [](const juce::File& a, const juce::File& b) {
            return a.getFileName().substring(7).getIntValue() > b.getFileName().substring(7).getIntValue();
        });
        for (const auto& dir : dirs)
        {
            if (dir.getFileName().substring(7).getIntValue() < 10)
                continue;
            if (auto exe = dir.getChildFile("python.exe"); exe.existsAsFile())
                return exe.getFullPathName();
        }
        return {};
#elif JUCE_MAC
        // Finder-launched .app bundles have minimal PATH, so check known install locations explicitly.
        juce::StringArray candidates;
        for (const auto* ver : { "3.12", "3.11", "3.13", "3.10" })
            candidates.add("/Library/Frameworks/Python.framework/Versions/" + juce::String(ver) + "/bin/python3");
        for (const auto* prefix : { "/opt/homebrew/bin", "/usr/local/bin" })
            for (const auto* name : { "python3.12", "python3.11", "python3.13", "python3.10", "python3" })
                candidates.add(juce::String(prefix) + "/" + name);
        candidates.add(juce::File::getSpecialLocation(juce::File::userHomeDirectory)
                           .getChildFile(".pyenv/shims/python3").getFullPathName());
        if (juce::File("/Library/Developer/CommandLineTools/usr/bin/python3").existsAsFile()
            || juce::File("/Applications/Xcode.app").isDirectory())
            candidates.add("/usr/bin/python3");

        for (const auto& cand : candidates)
        {
            if (!juce::File(cand).existsAsFile())
                continue;
            auto out = captureOutput({ cand, "-c", probe }, 15000);
            if (out.isNotEmpty() && juce::File(out).existsAsFile())
                return out;
        }
        return {};
#else
        for (const auto& cmd : { juce::StringArray { "python3", "-c", probe }, juce::StringArray { "python", "-c", probe } })
        {
            auto out = captureOutput(cmd, 15000);
            if (out.isNotEmpty() && juce::File(out).existsAsFile())
                return out;
        }
        return {};
#endif
    }

    juce::File projectRoot;
    Mode mode;
    juce::CriticalSection processLock;
    std::shared_ptr<juce::ChildProcess> activeProc;
    juce::String lastLine;
};

// Status strip at the top of the setup page.
class PythonBanner : public juce::Component, private juce::Timer
{
public:
    std::function<void()> onSetup, onInstallPython, onDownload, onRecheck;

    PythonBanner()
    {
        for (auto* b : { &primaryBtn, &secondaryBtn })
            addChildComponent(b);
        styleButton(primaryBtn, sf::kPrimary);
        styleButton(secondaryBtn, sf::kGhost);
        progress.setPercentageDisplay(false);
        addChildComponent(progress);
    }

    void setState(PythonEnvJob::State s, bool busy, const juce::String& message)
    {
        state = s;
        isBusy = busy;
        text = message;
        detail.clear();
        primaryBtn.setVisible(false);
        secondaryBtn.setVisible(false);
        progress.setVisible(busy);
        phase.clear();
        if (busy)
        {
            startedMs = juce::Time::getMillisecondCounter();
            startTimer(1000);
        }
        else
        {
            stopTimer();
        }
        if (!busy && s == PythonEnvJob::State::NeedsSetup)
            show(primaryBtn, "Install components", onSetup);
        else if (!busy && s == PythonEnvJob::State::NoPython)
        {
#if JUCE_MAC
            const bool hasBrew = juce::File("/opt/homebrew/bin/brew").existsAsFile()
                                 || juce::File("/usr/local/bin/brew").existsAsFile();
            if (hasBrew)
            {
                show(primaryBtn, "Install Python for me", onInstallPython);
                show(secondaryBtn, "Check again", onRecheck);
            }
            else
            {
                show(primaryBtn, "Get Python", onDownload);
                show(secondaryBtn, "Check again", onRecheck);
            }
#else
            show(primaryBtn, "Install Python for me", onInstallPython);
            show(secondaryBtn, "Check again", onRecheck);
#endif
        }
        else if (!busy && s == PythonEnvJob::State::Failed)
        {
            show(primaryBtn, "Try again", onSetup);
            show(secondaryBtn, "Get Python", onDownload);
        }
        resized();
        repaint();
    }

    void setDetail(const juce::String& d)
    {
        detail = d;
        if (d.startsWith("Creating Python environment"))
            phase = "Creating Python environment";
        else if (d.startsWith("Installing components"))
            phase = "Resolving and downloading Python packages";
        else if (d.startsWith("Installing collected packages:"))
        {
            phase = "Unpacking and installing Python packages";
            detail = "This step can be quiet for several minutes. Pip does not report an ETA.";
        }
        else if (d.startsWith("Successfully installed") || d.startsWith("Checking Python components"))
            phase = "Checking installed components";
        repaint();
    }

    bool isReady() const { return state == PythonEnvJob::State::Ready && !isBusy; }

    void paint(juce::Graphics& g) override
    {
        const auto& p = paletteOf(*this);
        auto col = isBusy ? p.accent
                          : (state == PythonEnvJob::State::Ready ? p.success
                                                                 : (state == PythonEnvJob::State::Unknown ? p.muted : p.warning));
        if (state == PythonEnvJob::State::Failed && !isBusy)
            col = p.danger;
        drawStatusStrip(g, p, getLocalBounds(), col);

        auto t = textArea;
        g.setColour(p.text);
        g.setFont(sf::font(14.0f, true));
        auto title = text;
        if (isBusy)
        {
            const auto seconds = (juce::Time::getMillisecondCounter() - startedMs) / 1000;
            title = (phase.isEmpty() ? text : phase) + "  (" + juce::String(seconds / 60) + ":"
                  + juce::String(seconds % 60).paddedLeft('0', 2) + ")";
        }
        g.drawText(title, t.removeFromTop(t.getHeight() / 2 + 2), juce::Justification::bottomLeft, true);
        g.setColour(p.muted);
        g.setFont(sf::font(12.5f));
        auto sub = detail.isNotEmpty() ? detail
                                       : (state == PythonEnvJob::State::NoPython
#if JUCE_MAC
                                              ? "Install Python 3.12 via Homebrew or python.org, then press Check again."
#else
                                              ? "Installs per-user, no admin needed. Or get it from python.org and press Check again."
#endif
                                              : (state == PythonEnvJob::State::Ready ? "Python and all components found." : juce::String()));
        g.drawText(sub, t, juce::Justification::topLeft, true);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced(16, 10);
        r.removeFromLeft(4);
        if (secondaryBtn.isVisible())
        {
            secondaryBtn.setBounds(r.removeFromRight(110).withSizeKeepingCentre(110, 32));
            r.removeFromRight(8);
        }
        if (primaryBtn.isVisible())
        {
            primaryBtn.setBounds(r.removeFromRight(170).withSizeKeepingCentre(170, 32));
            r.removeFromRight(12);
        }
        if (progress.isVisible())
        {
            progress.setBounds(r.removeFromRight(140).withSizeKeepingCentre(140, 6));
            r.removeFromRight(12);
        }
        textArea = r;
    }

private:
    void timerCallback() override { repaint(); }

    void show(juce::TextButton& b, const juce::String& label, std::function<void()>& action)
    {
        b.setButtonText(label);
        b.onClick = [&action] { if (action) action(); };
        b.setVisible(true);
    }

    PythonEnvJob::State state = PythonEnvJob::State::Unknown;
    bool isBusy = false;
    juce::String text { "Checking Python environment..." }, detail, phase;
    juce::uint32 startedMs = 0;
    double progressValue = -1.0;
    juce::ProgressBar progress { progressValue };
    juce::TextButton primaryBtn, secondaryBtn;
    juce::Rectangle<int> textArea;
};

// ---------------------------------------------------------------- Step 1
class SetupPage : public juce::Component, private juce::ListBoxModel
{
public:
    std::function<void()> onInstall, onUninstall;
    DetectedEnv env;

    SetupPage()
    {
        env = detectEnvironment();
        mergeExistingConfig(env);
#if JUCE_WINDOWS
        if (env.preserveBackend)
            originalFolders = env.folders;
#endif
        s2Row.setPath(env.s2Plugin);
        vst3Row.setPath(env.defaultVst3Dir);
        s2Row.onChange = [this] {
#if JUCE_WINDOWS
            constexpr bool pickBundleDirectory = true;
#else
            constexpr bool pickBundleDirectory = false;
#endif
            choose(pickBundleDirectory, "Select Serum 2 (Serum2.vst3)", "*.vst3", [this](juce::File f) {
                if (!isSerum2Plugin(f))
                {
                    showError("Select the installed Serum2.vst3 bundle.");
                    return;
                }
                s2Row.setPath(f.getFullPathName());
                clearError();
                refreshInUseWarning();
            });
        };
        vst3Row.onChange = [this] {
            choose(true, "Select the VST3 plugin folder", {}, [this](juce::File f) {
                vst3Row.setPath(f.getFullPathName());
                refreshInUseWarning();
            });
        };
        for (auto* c : { &s2Row, &vst3Row })
            addAndMakeVisible(c);
#if JUCE_WINDOWS
        clapRow.setPath(installedClap().getParentDirectory().getFullPathName());
        standaloneRow.setPath(installedStandalone().getParentDirectory().getFullPathName());
        for (auto* row : { &vst3Row, &clapRow, &standaloneRow })
            row->enableSelection([this] { clearError(); refreshInUseWarning(); updateInstallEnabled(); });
        const auto addDestination = [this](PathRow& row, const juce::String& title) {
            row.onChange = [this, &row, title] {
                choose(true, title, {}, [this, &row](juce::File folder) {
                    row.setPath(folder.getFullPathName());
                    clearError();
                });
            };
            addAndMakeVisible(row);
        };
        addDestination(clapRow, "Select the CLAP plugin folder");
        addDestination(standaloneRow, "Select the Sound Detox standalone folder");
#endif

        folderList.setModel(this);
        folderList.setRowHeight(44);
        addAndMakeVisible(folderList);

        styleButton(addFolderBtn, sf::kGhost);
        addFolderBtn.onClick = [this] { addFolder(); };
        addAndMakeVisible(addFolderBtn);

        styleButton(installBtn, sf::kPrimary);
        installBtn.onClick = [this] { if (onInstall) onInstall(); };
        addAndMakeVisible(installBtn);

        styleButton(uninstallBtn, sf::kLink);
        uninstallBtn.onClick = [this] { if (onUninstall) onUninstall(); };
        addAndMakeVisible(uninstallBtn);

        errorLabel.setColour(juce::Label::textColourId, juce::Colours::transparentBlack);
        errorLabel.setFont(sf::font(13.0f));
        errorLabel.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(errorLabel);

        styleButton(forceCloseBtn, sf::kDanger);
        forceCloseBtn.setTooltip("Force-close any DAW or background Sound Detox process locking Sound Detox.vst3");
        forceCloseBtn.onClick = [this] { handleForceClose(); };
        addChildComponent(forceCloseBtn);

#if JUCE_WINDOWS
        cfaToggle.setToggleState(true, juce::dontSendNotification);
        cfaToggle.setTooltip("Prevents Windows Security 'Protected folder access blocked' alerts while Sound Detox indexes libraries.");
        addAndMakeVisible(cfaToggle);
#else
        cfaToggle.setToggleState(false, juce::dontSendNotification);
        addChildComponent(cfaToggle);
#endif

        pyBanner.onSetup = [this] { runPythonJob(PythonEnvJob::Mode::Setup); };
        pyBanner.onInstallPython = [this] { runPythonJob(PythonEnvJob::Mode::InstallPython); };
        pyBanner.onRecheck = [this] { runPythonJob(PythonEnvJob::Mode::Check); };
#if JUCE_MAC
        pyBanner.onDownload = [] { juce::URL("https://www.python.org/downloads/macos/").launchInDefaultBrowser(); };
#else
        pyBanner.onDownload = [] { juce::URL("https://www.python.org/downloads/windows/").launchInDefaultBrowser(); };
#endif
        addAndMakeVisible(pyBanner);

        recount();
        if (env.extractError.isNotEmpty())
            showError(env.extractError);
        else
            refreshInUseWarning();
        runPythonJob(PythonEnvJob::Mode::Check);
    }

    ~SetupPage() override { pyJob.reset(); }

    bool isPreparingPython() const { return pyJob != nullptr; }

    juce::String s2Plugin() const { return s2Row.getPath(); }
    juce::File vst3Dir() const { return juce::File(vst3Row.getPath()); }
    const juce::Array<LibraryFolder>& folders() const { return env.folders; }
#if JUCE_WINDOWS
    InstallTargets installTargets() const
    {
        return { vst3Dir(), juce::File(clapRow.getPath()), juce::File(standaloneRow.getPath()),
                 vst3Row.isSelected(), clapRow.isSelected(), standaloneRow.isSelected() };
    }

    bool librarySettingsChanged() const
    {
        return s2Plugin() != env.s2Plugin
            || !std::equal(originalFolders.begin(), originalFolders.end(), env.folders.begin(), env.folders.end(),
                           [](const LibraryFolder& a, const LibraryFolder& b) {
                               return a.name == b.name && a.path == b.path && a.source == b.source && a.enabled == b.enabled;
                           });
    }
#endif
    bool allowDefenderCfa() const
    {
#if JUCE_WINDOWS
        return cfaToggle.getToggleState();
#else
        return false;
#endif
    }

    void showError(const juce::String& message, bool showForceClose = false)
    {
        errorLabel.setText(message, juce::dontSendNotification);
        errorLabel.setColour(juce::Label::textColourId, paletteOf(*this).danger);
        forceCloseBtn.setVisible(showForceClose);
        forceCloseBtn.setEnabled(true);
        resized();
        repaint();
    }

    void showStatus(const juce::String& message, bool success)
    {
        errorLabel.setText(message, juce::dontSendNotification);
        errorLabel.setColour(juce::Label::textColourId, success ? paletteOf(*this).success : paletteOf(*this).danger);
        forceCloseBtn.setVisible(false);
        resized();
        repaint();
    }

    void clearError()
    {
        errorLabel.setText({}, juce::dontSendNotification);
        forceCloseBtn.setVisible(false);
        resized();
    }

    void setBusy(bool busy)
    {
        installBusy = busy;
        updateInstallEnabled();
        installBtn.setButtonText(busy ? "Installing..." : "Install");
    }

    void lookAndFeelChanged() override
    {
        folderList.updateContent();
        folderList.repaint();
    }

    void paint(juce::Graphics& g) override
    {
        const auto& p = paletteOf(*this);
        drawSectionTitle(g, p, pluginsTitle, "Preset renderer", "Serum 2 is required for presets, not for samples");
        drawSectionTitle(g, p, foldersTitle, "Libraries", "");
        g.setColour(p.muted);
        g.setFont(sf::font(12.0f));
        g.drawFittedText("Optional .fxp support: set SOUND_DETOX_FXP_CONVERTER to your flp-extract-fxp executable before launch.",
                         converterHintArea, juce::Justification::centredLeft, 2);
#if JUCE_MAC
        drawSectionTitle(g, p, destTitle, "Install to", "VST3 folder (AU for Logic Pro is installed automatically)");
#else
        drawSectionTitle(g, p, destTitle, "Install to", "Choose the formats and folders to install or uninstall");
#endif
        if (env.folders.isEmpty())
        {
            g.setColour(p.muted);
            g.setFont(sf::font(13.0f));
            g.drawText("Add sample or preset folders now, or add them later in the plugin.",
                       folderList.getBounds(), juce::Justification::centred);
        }

        g.setColour(p.warning);
        g.setFont(sf::font(12.5f));
        g.drawText("If your DAW or Sound Detox is open, close it before installing - leaving it open can cause bugs.",
                   dawHintArea, juce::Justification::centredLeft, true);

        g.setColour(p.border);
        g.fillRect(footerLine);
        g.setColour(p.muted);
        g.setFont(sf::font(13.0f));
        g.drawText(summaryText(), summaryArea, juce::Justification::centredRight, true);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced(28, 18);
        pyBanner.setBounds(r.removeFromTop(58));
        r.removeFromTop(16);
        auto footer = r.removeFromBottom(44);
        footerLine = juce::Rectangle<int>(r.getX(), footer.getY() - 8, r.getWidth(), 1);  // in the gap above the buttons
        installBtn.setBounds(footer.removeFromRight(150).reduced(0, 4));
        uninstallBtn.setBounds(footer.removeFromLeft(80).reduced(0, 8));
        summaryArea = footer.reduced(12, 0);
        r.removeFromBottom(12);

        pluginsTitle = r.removeFromTop(24);
        r.removeFromTop(4);
        s2Row.setBounds(r.removeFromTop(34));
        converterHintArea = r.removeFromTop(34);
        r.removeFromTop(14);

        dawHintArea = r.removeFromBottom(20);
        r.removeFromBottom(4);
#if JUCE_WINDOWS
        cfaToggle.setBounds(r.removeFromBottom(24));
        r.removeFromBottom(6);
#endif
#if JUCE_WINDOWS
        standaloneRow.setBounds(r.removeFromBottom(30));
        clapRow.setBounds(r.removeFromBottom(30));
#endif
        vst3Row.setBounds(r.removeFromBottom(34));
        destTitle = r.removeFromBottom(24);
        r.removeFromBottom(10);

        auto ftitle = r.removeFromTop(24);
        addFolderBtn.setBounds(ftitle.removeFromRight(120).reduced(0, -2));
        foldersTitle = ftitle;
        r.removeFromTop(6);
        auto errRow = r.removeFromBottom(28);
        if (forceCloseBtn.isVisible())
        {
            forceCloseBtn.setBounds(errRow.removeFromRight(116).reduced(0, 1));
            errRow.removeFromRight(8);
        }
        errorLabel.setBounds(errRow);
        folderList.setBounds(r);
    }

private:
    int getNumRows() override { return folderSummaries.size(); }
    void paintListBoxItem(int, juce::Graphics&, int, int, bool) override {}

    juce::Component* refreshComponentForRow(int row, bool, juce::Component* existing) override
    {
        if (row < 0 || row >= folderSummaries.size())
        {
            delete existing;
            return nullptr;
        }
        auto* comp = dynamic_cast<FolderRow*>(existing);
        if (comp == nullptr)
        {
            delete existing;
            comp = new FolderRow();
        }
        const auto& folder = folderSummaries.getReference(row);
        comp->setFolder(folder);
        comp->onRemove = [this, path = folder.resolvedPath] {
            for (int i = env.folders.size(); --i >= 0;)
                if (resolveConfigPath(env.projectRoot, env.folders.getReference(i).path.trim()) == path)
                    env.folders.remove(i);
            recount();
        };
        return comp;
    }

    void addFolder()
    {
        choose(true, "Add a library folder", {}, [this](juce::File dir) {
            folderScanPending = true;
            addFolderBtn.setEnabled(false);
            updateInstallEnabled();
            showStatus("Checking folder for samples and presets...", true);
            juce::Component::SafePointer<SetupPage> safe(this);
            juce::Thread::launch([safe, dir] {
                const auto counts = sd::scanLibraryFolder(dir);
                juce::MessageManager::callAsync([safe, dir, counts] {
                    if (safe == nullptr)
                        return;
                    safe->folderScanPending = false;
                    safe->addFolderBtn.setEnabled(true);
                    if (counts.samples == 0 && counts.presets == 0)
                    {
                        safe->updateInstallEnabled();
                        safe->showError("No supported audio samples or Serum presets found in that folder.");
                        return;
                    }
                    const auto addSource = [&](const juce::String& source, int count) {
                        if (count == 0)
                            return;
                        for (const auto& f : safe->env.folders)
                            if (f.source == source && resolveConfigPath(safe->env.projectRoot, f.path.trim()) == dir)
                                return;
                        safe->env.folders.add({ dir.getFileName(), dir.getFullPathName(), source, true, count });
                    };
                    addSource("sample", counts.samples);
                    addSource("preset", counts.presets);
                    safe->recount();
                    safe->clearError();
                });
            });
        });
    }

    void recount()
    {
        sampleTotal = presetTotal = 0;
        folderSummaries.clear();
        for (auto& f : env.folders)
        {
            const auto path = resolveConfigPath(env.projectRoot, f.path.trim());
            auto* summary = std::find_if(folderSummaries.begin(), folderSummaries.end(),
                                         [&path](const FolderSummary& row) { return row.resolvedPath == path; });
            if (summary == folderSummaries.end())
            {
                folderSummaries.add({ f.name, f.path, path, {}, {} });
                summary = &folderSummaries.getReference(folderSummaries.size() - 1);
            }
            const bool sample = f.source == "sample";
            auto& detail = sample ? summary->samples : summary->presets;
            if (detail.isNotEmpty())
                continue;
            if (f.fileCount < 0)
                countLibraryFiles(f, path);
            (sample ? sampleTotal : presetTotal) += juce::jmax(0, f.fileCount);
            const juce::String type = sample ? "Samples" : "Presets";
            detail = !f.enabled ? type + " (disabled)"
                                : f.fileCount < 0 ? type
                                : withThousands(f.fileCount) + (sample ? " samples" : " presets");
        }
        folderList.updateContent();
        folderList.repaint();
        updateInstallEnabled();
        repaint();
    }

    void updateInstallEnabled()
    {
        bool hasSelection = true;
#if JUCE_WINDOWS
        hasSelection = vst3Row.isSelected() || clapRow.isSelected() || standaloneRow.isSelected();
#endif
        installBtn.setEnabled(!installBusy && !folderScanPending && pyBanner.isReady() && hasSelection);
        uninstallBtn.setEnabled(!installBusy && hasSelection);
        installBtn.setTooltip(!hasSelection ? "Select at least one format" : pyBanner.isReady() ? juce::String()
                                                                                             : "Set up Python first (see the banner above)");
    }

    void runPythonJob(PythonEnvJob::Mode mode)
    {
        pyJob = std::make_unique<PythonEnvJob>(env.projectRoot, mode);
        juce::Component::SafePointer<SetupPage> safe(this);
        pyJob->onLine = [safe](const juce::String& line) {
            juce::MessageManager::callAsync([safe, line] { if (safe != nullptr) safe->pyBanner.setDetail(line); });
        };
        pyJob->onDone = [safe](PythonEnvJob::State st, const juce::String&, const juce::String& msg) {
            juce::MessageManager::callAsync([safe, st, msg] {
                if (safe == nullptr)
                    return;
                safe->pyJob.reset();
                safe->pyBanner.setState(st, false, msg);
                safe->updateInstallEnabled();
            });
        };
        const juce::String title = mode == PythonEnvJob::Mode::Check ? "Checking Python environment..."
                                 : mode == PythonEnvJob::Mode::Setup ? "Installing Sound Detox components..."
                                                                     : "Installing Python...";
        pyBanner.setState(PythonEnvJob::State::Unknown, true, title);
        updateInstallEnabled();
        pyJob->startThread();
    }

    juce::String summaryText() const
    {
        return withThousands(sampleTotal) + " audio files  /  " + withThousands(presetTotal) + " preset files";
    }

    void choose(bool folder, const juce::String& title, const juce::String& patterns, std::function<void(juce::File)> done)
    {
        chooser = std::make_unique<juce::FileChooser>(title, juce::File(), patterns);
        const int flags = juce::FileBrowserComponent::openMode |
                          // On Windows any canSelectDirectories flag turns the native dialog into a
                          // folder-only picker, so a file picker must ask for files alone.
                          (folder ? juce::FileBrowserComponent::canSelectDirectories
                                  : juce::FileBrowserComponent::canSelectFiles);
        chooser->launchAsync(flags, [done](const juce::FileChooser& fc) {
            auto f = fc.getResult();
            if (f != juce::File())
                done(f);
        });
    }

    void refreshInUseWarning()
    {
#if JUCE_WINDOWS
        if (!vst3Row.isSelected())
            return;
#endif
        const auto procs = findLockingProcesses(vst3Dir());
        if (!procs.isEmpty())
            showError(formatInUseMessage(vst3Dir()), true);
        else if (forceCloseBtn.isVisible())
            clearError();
    }

    void handleForceClose()
    {
        forceCloseBtn.setEnabled(false);
        juce::String summary;
        const bool ok = forceCloseLockingProcesses(vst3Dir(), env.projectRoot, summary);
        showStatus(summary, ok);
    }

#if JUCE_WINDOWS
    juce::Array<LibraryFolder> originalFolders;
#endif
    PathRow s2Row { "Serum 2", false }, vst3Row { "VST3", true };
#if JUCE_WINDOWS
    PathRow clapRow { "CLAP", true }, standaloneRow { "Standalone", true };
#endif
    juce::ToggleButton cfaToggle { "Allow Python renderer in Windows Defender Controlled Folder Access" };
    juce::Array<FolderSummary> folderSummaries;
    juce::ListBox folderList;
    juce::TextButton addFolderBtn { "+ Add folder" };
    juce::TextButton installBtn { "Install" }, uninstallBtn { "Uninstall" };
    juce::TextButton forceCloseBtn { "Force close" };
    juce::Label errorLabel;
    juce::Rectangle<int> pluginsTitle, foldersTitle, converterHintArea, destTitle, dawHintArea, footerLine, summaryArea;
    std::unique_ptr<juce::FileChooser> chooser;
    int sampleTotal = 0, presetTotal = 0;
    bool installBusy = false, folderScanPending = false;
    PythonBanner pyBanner;
    std::unique_ptr<PythonEnvJob> pyJob;
};

// ---------------------------------------------------------------- Step 2
class IndexPage : public juce::Component
{
public:
    std::function<void()> onPauseResume, onFinishLater, onContinueAnyway;

    IndexPage()
    {
        progressBar.setPercentageDisplay(false);
        addAndMakeVisible(progressBar);
        styleButton(pauseBtn, sf::kGhost);
        pauseBtn.onClick = [this] { if (onPauseResume) onPauseResume(); };
        addAndMakeVisible(pauseBtn);
        styleButton(skipBtn, sf::kGhost);
        skipBtn.setTooltip("Stop indexing and use the plugin with the presets indexed so far");
        skipBtn.onClick = [this] { if (onContinueAnyway) onContinueAnyway(); };
        addAndMakeVisible(skipBtn);
        styleButton(laterBtn, sf::kLink);
        laterBtn.onClick = [this] { if (onFinishLater) onFinishLater(); };
        addChildComponent(laterBtn);
    }

    void setInstalledTo(const juce::String& dir) { installedTo = dir; repaint(); }

    void setRunning(bool running)
    {
        paused = !running;
        pausing = false;
        pauseBtn.setEnabled(true);
        skipBtn.setEnabled(true);
        pauseBtn.setButtonText(running ? "Pause" : "Resume");
        styleButton(pauseBtn, running ? sf::kGhost : sf::kPrimary);
        laterBtn.setVisible(!running);
        if (running && progress < 0.0)
            progress = -1.0;
        pauseBtn.repaint();
        repaint();
    }

    // Pause was clicked: the indexer is being stopped. Locks the buttons until it reports back.
    void setPausing()
    {
        pausing = true;
        pauseBtn.setEnabled(false);
        skipBtn.setEnabled(false);
        pauseBtn.setButtonText(u8("Pausing\xe2\x80\xa6"));
        repaint();
    }

    bool isPausing() const { return pausing; }

    void setError(const juce::String& message)
    {
        errorText = message;
        repaint();
    }

    void showProgress(const IndexRunner::Progress& p, const juce::String& eta)
    {
        last = p;
        errorText.clear();
        // rendered = done rendering, waiting for its CLAP embedding at the end of the round
        progress = p.total > 0 ? juce::jlimit(0.0, 1.0, (double) (p.indexed + p.rendered + p.failed) / p.total) : -1.0;
        etaText = eta;
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        const auto& p = paletteOf(*this);
        auto r = getLocalBounds().reduced(28, 18);

        g.setColour(p.text);
        g.setFont(sf::font(22.0f, true));
        g.drawText(paused ? "Indexing paused" : "Indexing your libraries", r.removeFromTop(34), juce::Justification::centredLeft);
        g.setColour(p.muted);
        g.setFont(sf::font(14.0f));
        g.drawFittedText("Samples are analysed directly. Presets are rendered through Serum 2 before analysis. "
                         "The plugin uses these fingerprints to find similar sounds.",
                         r.removeFromTop(44), juce::Justification::topLeft, 2);
        r.removeFromTop(10);

        // Warning banner
        auto banner = r.removeFromTop(54);
        drawStatusStrip(g, p, banner, p.warning);
        g.setColour(p.text);
        g.setFont(sf::font(14.0f, true));
        auto bt = banner.reduced(14, 8);
        g.drawText("Keep this window open until indexing finishes.", bt.removeFromTop(19), juce::Justification::centredLeft);
        g.setColour(p.muted);
        g.setFont(sf::font(13.0f));
        g.drawText("Only indexed sounds are searchable. You can pause and resume at any time.", bt,
                   juce::Justification::centredLeft, true);
        r.removeFromTop(22);

        // Checklist
        auto item = [&](int state, const juce::String& title, const juce::String& detail) {
            auto row = r.removeFromTop(46);
            auto dot = juce::Rectangle<float>((float) row.getX(), row.getY() + 3.0f, 22.0f, 22.0f);
            if (state == 2)
            {
                g.setColour(p.success);
                g.fillEllipse(dot);
                juce::Path tick;
                tick.startNewSubPath(dot.getX() + 6.0f, dot.getCentreY());
                tick.lineTo(dot.getX() + 9.5f, dot.getCentreY() + 4.0f);
                tick.lineTo(dot.getRight() - 5.5f, dot.getCentreY() - 4.0f);
                g.setColour(p.dark ? p.bg : p.surface);
                g.strokePath(tick, juce::PathStrokeType(2.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            }
            else if (state == 1)
            {
                g.setColour(paused ? p.warning : p.accent);
                g.drawEllipse(dot.reduced(1.5f), 2.5f);
                g.fillEllipse(dot.reduced(7.0f));
            }
            else
            {
                g.setColour(p.border);
                g.drawEllipse(dot.reduced(1.5f), 2.0f);
            }
            row.removeFromLeft(36);
            g.setColour(state == 0 ? p.muted : p.text);
            g.setFont(sf::font(15.0f, state == 1));
            g.drawText(title, row.removeFromTop(24), juce::Justification::centredLeft);
            g.setColour(p.muted);
            g.setFont(sf::font(13.0f));
            g.drawText(detail, row.removeFromTop(18), juce::Justification::centredLeft, true);
        };
        const bool finished = last.done;
        item(2, "Plugin installed", installedTo);
        item(finished ? 2 : 1, "Index libraries",
             last.total > 0 ? withThousands(last.indexed) + " of " + withThousands(last.total) + " indexed" +
                                  (last.failed > 0 ? u8(" \xc2\xb7 ") + juce::String(last.failed) + " could not be indexed" : juce::String())
                            : "Scanning library folders...");
#if JUCE_MAC
        item(finished ? 2 : 0, "Ready to use in any VST3 / AU DAW", "");
#else
        item(finished ? 2 : 0, "Ready to use in any VST3 DAW", "");
#endif
        r.removeFromTop(16);

        progressArea = r.removeFromTop(10);
        r.removeFromTop(10);
        auto info = r.removeFromTop(20);
        g.setColour(p.text);
        g.setFont(sf::font(13.0f, true));
        g.drawText(progress >= 0.0 ? juce::String(juce::roundToInt(progress * 100.0)) + "%" : "", info, juce::Justification::centredLeft);
        const bool halted = paused || pausing;
        g.setColour(halted ? p.warning : p.muted);
        g.setFont(sf::font(13.0f, halted));
        g.drawText(pausing ? u8("Pausing\xe2\x80\xa6") : (paused ? "Paused" : etaText), info, juce::Justification::centredRight);
        auto cur = r.removeFromTop(20);
        g.setColour(p.muted);
        g.setFont(sf::font(13.0f));
        if (errorText.isEmpty() && !halted)
            g.drawText(last.current, cur, juce::Justification::centredLeft, true);
        r.removeFromTop(6);

        if (errorText.isNotEmpty())
        {
            g.setColour(p.danger);
            g.drawFittedText(errorText, r.removeFromTop(40), juce::Justification::topLeft, 2);
        }
        else if (halted)
        {
            // yellow status strip, same style as the banner above
            auto strip = r.removeFromTop(34);
            drawStatusStrip(g, p, strip, p.warning);
            g.setColour(p.text);
            g.setFont(sf::font(13.0f, true));
            g.drawText(pausing ? u8("Pausing\xe2\x80\xa6 stopping work in progress.")
                               : u8("Indexing is paused. Progress is saved \xe2\x80\x94 press Resume to continue."),
                       strip.reduced(12, 0), juce::Justification::centredLeft, true);
            r.removeFromTop(10);
        }

        g.setColour(p.muted);
        g.setFont(sf::font(13.0f));
        g.drawFittedText("Indexing time depends on the number of new or changed files. You can pause and resume later.",
                         r.removeFromTop(40), juce::Justification::topLeft, 2);
    }

    void resized() override
    {
        // paint() lays out the text; it also sets progressArea, so do a dry layout here
        auto r = getLocalBounds().reduced(28, 18);
        r.removeFromTop(34 + 44 + 10 + 54 + 22 + 46 * 3 + 16);
        progressBar.setBounds(r.removeFromTop(10));
        auto footer = getLocalBounds().reduced(28, 18).removeFromBottom(44);
        pauseBtn.setBounds(footer.removeFromRight(130).reduced(0, 4));
        footer.removeFromRight(10);
        skipBtn.setBounds(footer.removeFromRight(160).reduced(0, 4));
        laterBtn.setBounds(footer.removeFromLeft(220).reduced(0, 8));
    }

    double progress = -1.0;

private:
    juce::ProgressBar progressBar { progress };
    juce::TextButton pauseBtn { "Pause" }, skipBtn { "Continue anyway" }, laterBtn { "Close and finish later" };
    IndexRunner::Progress last;
    juce::String installedTo, etaText, errorText;
    juce::Rectangle<int> progressArea;
    bool paused = false, pausing = false;
};

// ---------------------------------------------------------------- Step 3
class DonePage : public juce::Component
{
public:
    std::function<void()> onFinish;

    DonePage()
    {
        styleButton(finishBtn, sf::kPrimary);
        finishBtn.onClick = [this] { if (onFinish) onFinish(); };
        addAndMakeVisible(finishBtn);
    }

#if JUCE_WINDOWS
    void showPreservedIndex()
    {
        summary = "Updated without changing your library settings or index.";
        repaint();
    }
#endif

    // total > 0 means indexing was cut short with "Continue anyway".
    void setSummary(int indexed, int skipped, int total = 0)
    {
        if (total > 0)
            summary = withThousands(indexed) + " of " + withThousands(total) + " sounds indexed" +
                      u8(" \xc2\xb7 ") + "the plugin searches only these for now";
        else
            summary = withThousands(indexed) + " sounds indexed" +
                      (skipped > 0 ? u8(" \xc2\xb7 ") + juce::String(skipped) + " skipped" : juce::String());
        repaint();
    }

    void paint(juce::Graphics& g) override
    {
        const auto& p = paletteOf(*this);
        auto r = getLocalBounds().reduced(28, 18);
        r.removeFromTop(16);
        auto badge = r.removeFromTop(64).withSizeKeepingCentre(64, 64).toFloat();
        g.setColour(p.success.withAlpha(0.15f));
        g.fillRect(badge);
        g.setColour(p.success);
        g.drawRect(badge, 1.0f);
        juce::Path tick;
        tick.startNewSubPath(badge.getCentreX() - 10.0f, badge.getCentreY());
        tick.lineTo(badge.getCentreX() - 3.0f, badge.getCentreY() + 8.0f);
        tick.lineTo(badge.getCentreX() + 11.0f, badge.getCentreY() - 8.0f);
        g.setColour(p.success);
        g.strokePath(tick, juce::PathStrokeType(3.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        r.removeFromTop(16);

        g.setColour(p.text);
        g.setFont(sf::font(24.0f, true));
        g.drawText("Sound Detox is ready", r.removeFromTop(34), juce::Justification::centred);
        g.setColour(p.muted);
        g.setFont(sf::font(14.0f));
        g.drawText(summary, r.removeFromTop(22), juce::Justification::centred);
        r.removeFromTop(26);

        auto card = r.removeFromTop(150).withSizeKeepingCentre(juce::jmin(520, r.getWidth()), 150);
        drawPane(g, card, p.surface, p.border);
        auto c = card.reduced(20, 16);
        const juce::StringArray steps {
#if JUCE_MAC
            "Open your DAW (Logic Pro, Ableton, FL Studio, Reaper, Cubase, etc.) and rescan plugins if needed.",
            "Load \"Sound Detox\" as an AU or VST3 instrument.",
#else
            "In Bitwig, rescan plugins and insert \"Sound Detox\" as a CLAP audio effect.",
            "Use the VST3 instrument in other hosts, or open Sound Detox from the Windows Start menu.",
#endif
            "Drop a sample into Sound Detox to find similar sounds in your libraries."
        };
        for (int i = 0; i < steps.size(); ++i)
        {
            auto row = c.removeFromTop(38);
            auto num = row.removeFromLeft(26).withSizeKeepingCentre(22, 22).toFloat();
            g.setColour(p.accent.withAlpha(0.18f));
            g.fillRect(num);
            g.setColour(p.accent);
            g.setFont(sf::font(12.0f, true));
            g.drawText(juce::String(i + 1), num, juce::Justification::centred);
            g.setColour(p.text);
            g.setFont(sf::font(14.0f));
            g.drawText(steps[i], row.withTrimmedLeft(10), juce::Justification::centredLeft, true);
        }
        g.setColour(p.muted);
        g.setFont(sf::font(13.0f));
        g.drawText("Add or update libraries later from inside the plugin.", r.removeFromTop(40),
                   juce::Justification::centred);
    }

    void resized() override
    {
        auto footer = getLocalBounds().reduced(28, 18).removeFromBottom(44);
        finishBtn.setBounds(footer.removeFromRight(130).reduced(0, 4));
    }

private:
    juce::TextButton finishBtn { "Finish" };
    juce::String summary;
};
} // namespace

// ---------------------------------------------------------------- Shell
// In-window confirmation card drawn over a dimmed installer (instead of a separate OS-styled
// AlertWindow): follows the light / dark palette, Esc = the safe button, Enter = the primary one.
class ConfirmOverlay : public juce::Component
{
public:
    enum class Kind { warning, info, error };

    struct Spec
    {
        Kind kind = Kind::warning;
        juce::String title, message;
        juce::String primary { "OK" };  // safe / default action
        juce::String secondary;         // optional, drawn as a danger button on the left of primary
    };

    ConfirmOverlay()
    {
        setWantsKeyboardFocus(true);
        primaryBtn.getProperties().set(sf::kRole, sf::kPrimary);
        secondaryBtn.getProperties().set(sf::kRole, sf::kDanger);
        primaryBtn.onClick = [this] { finish(true); };
        secondaryBtn.onClick = [this] { finish(false); };
        addAndMakeVisible(primaryBtn);
        addChildComponent(secondaryBtn);
    }

    // `done(true)` for the primary button / Enter / Esc / click outside, `done(false)` for secondary.
    void show(const Spec& s, std::function<void(bool primaryChosen)> done)
    {
        spec = s;
        onDone = std::move(done);
        primaryBtn.setButtonText(spec.primary);
        secondaryBtn.setButtonText(spec.secondary);
        secondaryBtn.setVisible(spec.secondary.isNotEmpty());
        setVisible(true);
        toFront(true);
        resized();
        repaint();
        grabKeyboardFocus();
    }

    bool isShowing() const { return isVisible(); }

    void dismiss()
    {
        setVisible(false);
        onDone = nullptr;
    }

    void paint(juce::Graphics& g) override
    {
        const auto& p = palette();
        g.fillAll(juce::Colours::black.withAlpha(p.dark ? 0.55f : 0.32f));

        const auto c = card.toFloat();
        drawPane(g, card, p.surface, p.border);

        const auto tint = spec.kind == Kind::error ? p.danger : spec.kind == Kind::info ? p.success : p.warning;
        const auto badge = juce::Rectangle<float>(c.getX() + kPad, c.getY() + kPad, kBadge, kBadge);
        g.setColour(tint.withAlpha(p.dark ? 0.18f : 0.14f));
        g.fillRect(badge);
        g.setColour(tint);
        const auto ctr = badge.getCentre();
        if (spec.kind == Kind::info)
        {
            juce::Path tick;
            tick.startNewSubPath(ctr.x - 6.0f, ctr.y + 0.5f);
            tick.lineTo(ctr.x - 1.5f, ctr.y + 5.0f);
            tick.lineTo(ctr.x + 7.0f, ctr.y - 4.5f);
            g.strokePath(tick, juce::PathStrokeType(2.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }
        else
        {
            g.fillRoundedRectangle(ctr.x - 1.5f, ctr.y - 8.0f, 3.0f, 10.5f, 1.5f);
            g.fillEllipse(ctr.x - 2.0f, ctr.y + 4.5f, 4.0f, 4.0f);
        }

        g.setColour(p.text);
        g.setFont(sf::font(17.0f, true));
        g.drawText(spec.title, titleArea, juce::Justification::centredLeft, true);

        messageLayout().draw(g, messageArea.toFloat());
    }

    void resized() override
    {
        const int w = juce::jmin(460, getWidth() - 48);
        const int textX = kPad + (int) kBadge + 16;
        const int textW = w - textX - kPad;
        const int msgH = (int) std::ceil(messageLayout(textW).getHeight());
        const int h = kPad + 26 + 8 + msgH + 26 + 36 + kPad;

        card = getLocalBounds().withSizeKeepingCentre(w, h);
        titleArea = { card.getX() + textX, card.getY() + kPad + (int) (kBadge - 26) / 2, textW, 26 };
        messageArea = { titleArea.getX(), titleArea.getBottom() + 8, textW, msgH };

        auto row = card.reduced(kPad).removeFromBottom(36);
        const auto fit = [](juce::TextButton& b) { return juce::jmax(110, b.getBestWidthForHeight(36) + 28); };
        primaryBtn.setBounds(row.removeFromRight(fit(primaryBtn)));
        row.removeFromRight(10);
        if (secondaryBtn.isVisible())
            secondaryBtn.setBounds(row.removeFromRight(fit(secondaryBtn)));
    }

    void mouseDown(const juce::MouseEvent& e) override
    {
        if (!card.contains(e.getPosition()))
            finish(true);
    }

    bool keyPressed(const juce::KeyPress& k) override
    {
        if (k == juce::KeyPress::escapeKey || k == juce::KeyPress::returnKey)
        {
            finish(true);
            return true;
        }
        return true;  // modal: swallow everything else
    }

private:
    static constexpr int kPad = 24;
    static constexpr float kBadge = 40.0f;

    const sf::Palette& palette() const
    {
        static const sf::Palette fallback = sf::makeLightPalette();
        auto* lf = dynamic_cast<sf::LookAndFeel*>(&getLookAndFeel());
        return lf != nullptr ? lf->palette() : fallback;
    }

    juce::TextLayout messageLayout(int width = -1) const
    {
        juce::AttributedString s;
        s.append(spec.message, sf::font(14.0f), palette().muted);
        s.setLineSpacing(3.0f);
        juce::TextLayout layout;
        layout.createLayout(s, (float) (width > 0 ? width : messageArea.getWidth()));
        return layout;
    }

    void finish(bool primaryChosen)
    {
        if (!isVisible())
            return;
        setVisible(false);
        if (auto cb = std::move(onDone))
            cb(primaryChosen);
    }

    Spec spec;
    std::function<void(bool)> onDone;
    juce::TextButton primaryBtn, secondaryBtn;
    juce::Rectangle<int> card, titleArea, messageArea;
};

class InstallerContentComponent : public juce::Component
{
public:
    InstallerContentComponent()
    {
        setLookAndFeel(&lf);
        setSize(780, 716);

        themeToggle.onClick = [this] {
            lf.setDark(!lf.isDark());
            sendLookAndFeelChange();
            repaint();
        };
        addAndMakeVisible(themeToggle);
        addAndMakeVisible(stepper);

        setup.onInstall = [this] { install(); };
        setup.onUninstall = [this] { uninstall(); };
        indexPage.onPauseResume = [this] {
            if (indexPage.isPausing())
                return;
            runner != nullptr ? pauseIndexing() : startIndexing();
        };
        indexPage.onContinueAnyway = [this] { confirmContinueAnyway(); };
        indexPage.onFinishLater = [] { juce::JUCEApplication::getInstance()->systemRequestedQuit(); };
        done.onFinish = [] { juce::JUCEApplication::getInstance()->systemRequestedQuit(); };
        addAndMakeVisible(setup);
        addChildComponent(indexPage);
        addChildComponent(done);
        addChildComponent(dialog);  // after the pages: drawn on top of them
        showStep(0);
    }

    ~InstallerContentComponent() override
    {
        runner.reset();  // kills the indexer process; progress so far is kept
        setLookAndFeel(nullptr);
    }

    bool isIndexing() const { return runner != nullptr; }

    // Design check only (`SoundDetoxSetup.exe --preview-page 1|2`): shows a page with sample data.
    void previewPage(int page)
    {
        IndexRunner::Progress p;
        p.total = 4005;
        p.indexed = 1534;
        p.failed = 2;
        p.current = "[serum2] rendered: BASS.SerumPreset";
        indexPage.setInstalledTo("Installed to C:/Program Files/Common Files/VST3");
        indexPage.setRunning(true);
        indexPage.showProgress(p, "about 27 min left");
        done.setSummary(3999, 6);
        showStep(page);
    }
    int indexedSoFar() const { return lastProgress.indexed; }
    int totalSounds() const { return lastProgress.total; }

    void paint(juce::Graphics& g) override
    {
        const auto& p = lf.palette();
        g.fillAll(p.bg);
        auto header = getLocalBounds().removeFromTop(kHeaderH);
        g.setColour(p.surface);
        g.fillRect(header);
        g.setColour(p.border);
        g.fillRect(header.removeFromBottom(1));

        auto branding = header.withTrimmedLeft(28).withTrimmedRight(80);
        sf::Logo::drawAppIcon(g, branding.removeFromLeft(42).withSizeKeepingCentre(40, 40).toFloat());
        branding.removeFromLeft(12);
        g.setColour(p.text);
        g.setFont(sf::font(22.0f, true));
        g.drawText("Sound Detox Setup", branding.removeFromTop(36), juce::Justification::bottomLeft);
        g.setColour(p.muted);
        g.setFont(sf::font(13.0f));
        g.drawText("by lil grass block", branding, juce::Justification::topLeft);

        g.setColour(p.border);
        g.fillRect(0, kHeaderH + kStepperH, getWidth(), 1);
    }

    void resized() override
    {
        auto r = getLocalBounds();
        auto header = r.removeFromTop(kHeaderH);
        themeToggle.setBounds(header.removeFromRight(64).withSizeKeepingCentre(28, 28));
        stepper.setBounds(r.removeFromTop(kStepperH).reduced(28, 0));
        r.removeFromTop(1);
        for (auto* page : std::initializer_list<juce::Component*> { &setup, &indexPage, &done })
            page->setBounds(r);
        dialog.setBounds(getLocalBounds());
    }

    void requestClose(std::function<void()> closeNow)
    {
        if (dialog.isShowing())
            return;
        if (setup.isPreparingPython())
        {
            ConfirmOverlay::Spec s;
            s.title = "Setup is still installing components";
            s.message = "Closing now stops the Python setup. You can run it again next time.";
            s.primary = "Keep installing";
            s.secondary = "Close anyway";
            dialog.show(s, [closeNow](bool keep) { if (!keep) closeNow(); });
            return;
        }
        if (!isIndexing())
        {
            closeNow();
            return;
        }
        ConfirmOverlay::Spec s;
        s.title = "Indexing isn't finished";
        s.message = "Only " + withThousands(indexedSoFar()) + " of " + withThousands(totalSounds()) +
                    " sounds are indexed so far. The plugin won't find the others until indexing completes.\n\n"
                    "You can resume later by running this setup again.";
        s.primary = "Keep indexing";
        s.secondary = "Close anyway";
        dialog.show(s, [closeNow](bool keep) { if (!keep) closeNow(); });
    }

    // Design check only (`SoundDetoxSetup.exe --preview-dialog [--dark]`): shows the close confirmation.
    void previewDialog(bool dark)
    {
        if (dark != lf.isDark())
            themeToggle.onClick();
        ConfirmOverlay::Spec s;
        s.title = "Setup is still installing components";
        s.message = "Closing now stops the Python setup. You can run it again next time.";
        s.primary = "Keep installing";
        s.secondary = "Close anyway";
        dialog.show(s, [](bool) {});
    }

private:
    void showStep(int s)
    {
        stepper.setStep(s);
        setup.setVisible(s == 0);
        indexPage.setVisible(s == 1);
        done.setVisible(s == 2);
    }

    void install()
    {
        setup.setBusy(true);
        juce::String msg;
        bool inUse = false;
        bool setupChanged = false;
        const InstallTargets* targets = nullptr;
#if JUCE_WINDOWS
        setupChanged = setup.env.preserveBackend && setup.librarySettingsChanged();
        const auto selected = setup.installTargets();
        targets = &selected;
#endif
        const bool ok = performInstall(setup.env, setup.vst3Dir(), setup.s2Plugin(), setup.folders(), msg,
                                       setup.allowDefenderCfa(), &inUse, setupChanged, false, targets);
        setup.setBusy(false);
        if (!ok)
        {
            setup.showError(msg, inUse);
            return;
        }
        setup.clearError();
#if JUCE_WINDOWS
        if (setup.env.preserveBackend && !setupChanged)
        {
            done.showPreservedIndex();
            showStep(2);
            return;
        }
#endif
        indexPage.setInstalledTo(msg);
        showStep(1);
        startIndexing();
    }

    void uninstall()
    {
        juce::String msg;
        bool inUse = false;
        const InstallTargets* targets = nullptr;
#if JUCE_WINDOWS
        const auto selected = setup.installTargets();
        targets = &selected;
#endif
        const bool ok = performUninstall(setup.vst3Dir(), msg, &inUse, targets);
        if (!ok && inUse)
        {
            setup.showError(msg, true);
            return;
        }
        ConfirmOverlay::Spec s;
        s.kind = ok ? ConfirmOverlay::Kind::info : ConfirmOverlay::Kind::error;
        s.title = ok ? "Uninstalled" : "Uninstall failed";
        s.message = msg + (ok ? "\n\nYour preset index in the project folder was kept." : "");
        dialog.show(s, [](bool) {});
    }

    void startIndexing()
    {
        runner = std::make_unique<IndexRunner>(setup.env.projectRoot);
        juce::Component::SafePointer<InstallerContentComponent> safe(this);
        runner->onProgress = [safe](const IndexRunner::Progress& p) {
            juce::MessageManager::callAsync([safe, p] { if (safe != nullptr) safe->onProgress(p); });
        };
        runner->onFinished = [safe](bool ok, bool paused, const juce::String& message, const IndexRunner::Progress& p) {
            juce::MessageManager::callAsync([safe, ok, paused, message, p] {
                if (safe != nullptr)
                    safe->onFinished(ok, paused, message, p);
            });
        };
        runStartMs = juce::Time::getMillisecondCounterHiRes();
        doneAtStart = -1;
        indexPage.progress = -1.0;
        indexPage.setRunning(true);
        runner->startThread();
    }

    void pauseIndexing()
    {
        if (runner == nullptr)
            return;
        indexPage.setPausing();
        runner->requestStop();  // non-blocking; run() then reports "paused" through onFinished
    }

    void confirmContinueAnyway()
    {
        if (dialog.isShowing())
            return;
        const int indexed = lastProgress.indexed, total = lastProgress.total;
        ConfirmOverlay::Spec s;
        s.title = "Continue without the rest?";
        s.message = (total > 0 ? "Only " + withThousands(indexed) + " of " + withThousands(total) + " sounds are indexed. "
                               : juce::String("Indexing hasn't finished. "))
#if JUCE_WINDOWS
                    + "Only indexed sounds will be searchable. Resume indexing later in the plugin.";
#else
                    + "Only indexed sounds will be searchable. Resume indexing later in the plugin or by running setup again.";
#endif
        s.primary = "Keep indexing";
        s.secondary = "Continue anyway";
        juce::Component::SafePointer<InstallerContentComponent> safe(this);
        dialog.show(s, [safe](bool keep) {
            if (safe == nullptr || keep)
                return;
            safe->finishEarly();
        });
    }

    void finishEarly()
    {
        if (runner == nullptr && lastProgress.done)
            return;
        if (runner != nullptr)
        {
            skipToDone = true;
            indexPage.setPausing();
            runner->requestStop();  // onFinished then shows the Done page
            return;
        }
        showDonePartial();
    }

    void showDonePartial()
    {
        skipToDone = false;
        done.setSummary(lastProgress.indexed, lastProgress.failed, lastProgress.total);
        showStep(2);
    }

    void onProgress(const IndexRunner::Progress& p)
    {
        if (runner == nullptr || p.total <= 0)
            return;
        lastProgress = p;
        const int doneCount = p.indexed + p.failed;
        if (doneAtStart < 0)
        {
            doneAtStart = doneCount;
            runStartMs = juce::Time::getMillisecondCounterHiRes();
        }
        juce::String eta;
        const double elapsedSec = (juce::Time::getMillisecondCounterHiRes() - runStartMs) / 1000.0;
        const int doneThisRun = doneCount - doneAtStart;
        const int needSamples = juce::jlimit(1, 20, p.total - doneAtStart);  // fewer than 20 left: don't wait for 20
        if (doneThisRun >= needSamples && elapsedSec > 5.0)
        {
            const int minutes = (int) std::ceil((p.total - doneCount) * (elapsedSec / doneThisRun) / 60.0);
            eta = "about " + juce::String(juce::jmax(1, minutes)) + " min left";
        }
        else
            eta = "estimating time...";
        indexPage.showProgress(p, eta);
    }

    void onFinished(bool ok, bool paused, const juce::String& message, const IndexRunner::Progress& p)
    {
        runner.reset();
        if (p.total > 0)
            lastProgress = p;
        if (ok)
        {
            skipToDone = false;
            dialog.dismiss();
            done.setSummary(lastProgress.indexed, lastProgress.failed);
            showStep(2);
            return;
        }
        if (skipToDone)
        {
            showDonePartial();
            return;
        }
        indexPage.setRunning(false);
        if (!paused)
            indexPage.setError(message);
    }

    sf::LookAndFeel lf;
    static constexpr int kHeaderH = 64;
    static constexpr int kStepperH = 40;

    sf::ThemeToggle themeToggle;
    Stepper stepper;
    SetupPage setup;
    IndexPage indexPage;
    DonePage done;
    ConfirmOverlay dialog;  // declared last-ish so it is created after the pages and sits above them
    std::unique_ptr<IndexRunner> runner;
    IndexRunner::Progress lastProgress;
    double runStartMs = 0.0;
    int doneAtStart = -1;
    bool skipToDone = false;
};

class InstallerWindow : public juce::DocumentWindow
{
public:
    InstallerWindow()
        : DocumentWindow("Sound Detox Setup", sf::makeDarkPalette().bg, DocumentWindow::closeButton | DocumentWindow::minimiseButton)
    {
        setUsingNativeTitleBar(true);
        content = new InstallerContentComponent();
        setContentOwned(content, true);
        centreWithSize(getWidth(), getHeight());
        setVisible(true);
    }

    void preview(int page) { content->previewPage(page); }
    void previewDialog(bool dark) { content->previewDialog(dark); }

    void closeButtonPressed() override
    {
        content->requestClose([] { juce::JUCEApplication::getInstance()->systemRequestedQuit(); });
    }

private:
    InstallerContentComponent* content = nullptr;
};

class SerumFinderInstallerApp : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override { return "Sound Detox Setup"; }
    const juce::String getApplicationVersion() override { return "1.1.1"; }

    void initialise(const juce::String& commandLine) override
    {
        juce::StringArray tokens;
        tokens.addTokens(commandLine, true);
#if JUCE_WINDOWS
        const bool upgradeOnly = tokens.contains("--upgrade-only");
#else
        constexpr bool upgradeOnly = false;
#endif
        if (tokens.contains("--silent") || upgradeOnly)
        {
            juce::String upgradeDir;
            if (upgradeOnly && !(tokens.size() == 1
                  || (tokens.size() == 3 && tokens[0] == "--upgrade-only" && tokens[1] == "--vst3-dir"
                      && juce::File::isAbsolutePath(upgradeDir = tokens[2].unquoted()))))
            {
                std::fprintf(stderr, "Usage: SoundDetoxSetup.exe --upgrade-only [--vst3-dir <absolute directory>]\n");
                setApplicationReturnValue(1);
                quit();
                return;
            }
            auto env = detectEnvironment(upgradeOnly);
            if (!upgradeOnly)
                mergeExistingConfig(env);
            juce::String vst3Dir = upgradeDir.isNotEmpty() ? upgradeDir : env.defaultVst3Dir;
            if (!upgradeOnly)
                for (int i = 0; i < tokens.size() - 1; ++i)
                    if (tokens[i] == "--vst3-dir")
                        vst3Dir = tokens[i + 1].unquoted();
            juce::String msg;
            const bool ok = performInstall(env, juce::File(vst3Dir), env.s2Plugin, env.folders, msg,
                                           !upgradeOnly, nullptr, false, upgradeOnly);
            std::fprintf(upgradeOnly && !ok ? stderr : stdout, "%s\n", msg.toRawUTF8());
            setApplicationReturnValue(ok ? 0 : 1);
            quit();
            return;
        }
        mainWindow = std::make_unique<InstallerWindow>();
        if (const int i = tokens.indexOf("--preview-page"); i >= 0 && i + 1 < tokens.size())
            mainWindow->preview(tokens[i + 1].getIntValue());
        if (tokens.contains("--preview-dialog"))
            mainWindow->previewDialog(tokens.contains("--dark"));
    }

    void systemRequestedQuit() override
    {
        // Close path from buttons and the OS: buttons only call this after confirming
        quit();
    }

    void shutdown() override { mainWindow.reset(); }

private:
    std::unique_ptr<InstallerWindow> mainWindow;
};

START_JUCE_APPLICATION(SerumFinderInstallerApp)
