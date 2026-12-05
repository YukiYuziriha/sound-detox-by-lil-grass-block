#include "ResultTrash.h"
#include <filesystem>

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
 #include <shlobj.h>
 #include <shlguid.h>
 #include <sherrors.h>
 #include <knownfolders.h>
 #include <wrl/client.h>
#endif

juce::String sf::moveOriginalToTrash(const juce::File& file)
{
#if JUCE_WINDOWS || JUCE_MAC
    const auto& path = file.getFullPathName();
    if (!juce::File::isAbsolutePath(path))
        return "The original path is not absolute.";

    std::error_code fileError;
   #if JUCE_WINDOWS
    const auto* pathChars = path.toWideCharPointer();
    const auto attrs = GetFileAttributesW(pathChars);
    if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0
        || !std::filesystem::is_regular_file(std::filesystem::symlink_status(pathChars, fileError)))
   #else
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path.toRawUTF8(), fileError)))
   #endif
        return "The original is missing, inaccessible, or not a regular file.";

   #if JUCE_WINDOWS
    // Do not follow a junction, symlink or mount point to a different file than the confirmed path.
    for (auto parentDir = file.getParentDirectory(); parentDir != juce::File(); )
    {
        const auto parentAttrs = GetFileAttributesW(parentDir.getFullPathName().toWideCharPointer());
        if (parentAttrs == INVALID_FILE_ATTRIBUTES || (parentAttrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0)
            return "The original's folder is inaccessible or redirects to another location.";

        auto next = parentDir.getParentDirectory();
        if (next == parentDir)
            break;
        parentDir = std::move(next);
    }

    // JUCE 8.0.6 uses SHFileOperation(FO_DELETE) with best-effort FOF_ALLOWUNDO.
    // Use the Shell's recycle-only transfer method, not its delete operation.
    const auto init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    if (FAILED(init))
        return "Could not initialize the Windows Recycle Bin operation.";
    struct Apartment { ~Apartment() { CoUninitialize(); } } apartment;

    using Microsoft::WRL::ComPtr;
    ComPtr<IShellItem> item, parent, bin, recycled;
    ComPtr<ITransferSource> transfer;
    auto hr = SHCreateItemFromParsingName(pathChars, nullptr, IID_PPV_ARGS(item.GetAddressOf()));
    if (SUCCEEDED(hr))
    {
        SFGAOF flags = 0;
        hr = item->GetAttributes(SFGAO_FILESYSTEM | SFGAO_FOLDER, &flags);
        if (FAILED(hr) || (flags & SFGAO_FILESYSTEM) == 0 || (flags & SFGAO_FOLDER) != 0)
            return "The Windows Shell did not identify the original as a single file.";
        hr = item->GetParent(parent.GetAddressOf());
    }
    if (SUCCEEDED(hr))
        hr = parent->BindToHandler(nullptr, BHID_Transfer, IID_PPV_ARGS(transfer.GetAddressOf()));
    if (SUCCEEDED(hr))
    {
        // The Recycle Bin is virtual; resolve its Shell PIDL, not a filesystem path.
        PIDLIST_ABSOLUTE binId = nullptr;
        hr = SHGetKnownFolderIDList(FOLDERID_RecycleBinFolder, KF_FLAG_DEFAULT, nullptr, &binId);
        if (SUCCEEDED(hr))
            hr = SHCreateItemFromIDList(binId, IID_PPV_ARGS(bin.GetAddressOf()));
        if (binId != nullptr)
            ILFree(binId);
    }
    if (SUCCEEDED(hr))
        hr = transfer->RecycleItem(item.Get(), bin.Get(), TSF_NORMAL, recycled.GetAddressOf());
    // The Shell can report a completed recycle as DONT_PROCESS_CHILDREN, even for one file.
    const bool completed = hr == S_OK || hr == COPYENGINE_S_DONT_PROCESS_CHILDREN;
    const bool gone = GetFileAttributesW(pathChars) == INVALID_FILE_ATTRIBUTES && GetLastError() == ERROR_FILE_NOT_FOUND;
    if (!completed || recycled.Get() == nullptr || !gone)
        return "Windows could not recycle the original (0x" + juce::String::toHexString(static_cast<juce::uint32>(hr)) + ").";
   #else
    // JUCE 8.0.6 calls NSFileManager trashItemAtURL and has no delete fallback.
    if (!file.moveToTrash() || file.exists())
        return "macOS could not move the original to Trash.";
   #endif
    return {};
#else
    juce::ignoreUnused(file);
    return "Moving to the system Trash is not supported on this platform.";
#endif
}
