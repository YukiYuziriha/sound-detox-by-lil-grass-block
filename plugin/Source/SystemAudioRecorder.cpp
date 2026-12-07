#include "SystemAudioRecorder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <mutex>
#include <thread>

#if defined(_WIN32)
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
 #include <objbase.h>
 #include <mmdeviceapi.h>
 #include <audioclient.h>
 #include <propsys.h>
 #ifdef _MSC_VER
  #pragma comment(lib, "ole32.lib")
 #endif
#endif

namespace sf
{
struct SystemAudioRecorder::Impl
{
    std::thread thread;
    std::atomic<bool> running { false };
    std::atomic<bool> stoppedByItself { false };
    std::atomic<bool> paused { false };  // packets are read and dropped while set
    std::atomic<int> sampleRate { 0 };
    std::atomic<int> numChannels { 0 };
    std::atomic<long long> framesCaptured { 0 };
    std::atomic<float> peak { 0.0f };
    double maxSeconds { 60.0 };

    mutable std::mutex mutex;  // guards samples and asyncError
    std::vector<float> samples;
    std::string asyncError;

    void join()
    {
        if (thread.joinable())
            thread.join();
    }
};

#if defined(_WIN32)
namespace
{
template <typename T>
void safeRelease(T*& p)
{
    if (p != nullptr)
    {
        p->Release();
        p = nullptr;
    }
}

std::string hrText(const char* what, HRESULT hr)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), " (0x%08lX)", static_cast<unsigned long>(hr));
    return std::string(what) + buf;
}

// PKEY_Device_FriendlyName, defined here so we need neither INITGUID nor an extra import library.
const PROPERTYKEY kFriendlyNameKey = {
    { 0xa45c254e, 0xdf1c, 0x4efd, { 0x80, 0x20, 0x67, 0xd1, 0x46, 0xa8, 0x50, 0xe0 } }, 14
};

// COM on the calling thread for the lifetime of the object. A thread that already runs COM in
// another apartment (RPC_E_CHANGED_MODE) can still use the MMDevice API; we just must not
// uninitialize it.
struct ComScope
{
    bool owns { false };
    ComScope()
    {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        owns = SUCCEEDED(hr);
    }
    ~ComScope()
    {
        if (owns)
            CoUninitialize();
    }
};

enum class SampleKind { Float32, Int16, Int24, Int32, Unsupported };

SampleKind sampleKindFor(const WAVEFORMATEX* wfx)
{
    bool isFloat = (wfx->wFormatTag == WAVE_FORMAT_IEEE_FLOAT);
    bool isPcm = (wfx->wFormatTag == WAVE_FORMAT_PCM);
    if (wfx->wFormatTag == WAVE_FORMAT_EXTENSIBLE && wfx->cbSize >= 22)
    {
        // SubFormat: {00000003-0000-0010-8000-00AA00389B71} float, {00000001-...} PCM
        const auto* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(wfx);
        isFloat = (ext->SubFormat.Data1 == 3);
        isPcm = (ext->SubFormat.Data1 == 1);
    }
    if (isFloat && wfx->wBitsPerSample == 32)
        return SampleKind::Float32;
    if (isPcm)
    {
        switch (wfx->wBitsPerSample)
        {
            case 16: return SampleKind::Int16;
            case 24: return SampleKind::Int24;
            case 32: return SampleKind::Int32;
            default: break;
        }
    }
    return SampleKind::Unsupported;
}

float readSample(const BYTE* p, SampleKind kind)
{
    switch (kind)
    {
        case SampleKind::Float32:
        {
            float v;
            std::memcpy(&v, p, sizeof(v));
            return std::isfinite(v) ? v : 0.0f;
        }
        case SampleKind::Int16:
        {
            int16_t v;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<float>(v) / 32768.0f;
        }
        case SampleKind::Int24:
        {
            const int32_t v = static_cast<int32_t>((static_cast<uint32_t>(p[0]) << 8)
                                                   | (static_cast<uint32_t>(p[1]) << 16)
                                                   | (static_cast<uint32_t>(p[2]) << 24))
                              >> 8;
            return static_cast<float>(v) / 8388608.0f;
        }
        case SampleKind::Int32:
        {
            int32_t v;
            std::memcpy(&v, p, sizeof(v));
            return static_cast<float>(static_cast<double>(v) / 2147483648.0);
        }
        case SampleKind::Unsupported:
        default:
            return 0.0f;
    }
}

void captureThread(SystemAudioRecorder::Impl* impl, std::wstring deviceId, std::promise<std::string> ready)
{
    ComScope com;
    IMMDeviceEnumerator* enumerator = nullptr;
    IMMDevice* device = nullptr;
    IAudioClient* captureClient = nullptr;
    IAudioCaptureClient* capture = nullptr;
    IAudioClient* silenceClient = nullptr;
    IAudioRenderClient* silenceRender = nullptr;
    WAVEFORMATEX* wfx = nullptr;
    bool promiseSet = false;

    auto cleanup = [&] {
        if (captureClient != nullptr)
            captureClient->Stop();
        if (silenceClient != nullptr)
            silenceClient->Stop();
        safeRelease(capture);
        safeRelease(captureClient);
        safeRelease(silenceRender);
        safeRelease(silenceClient);
        safeRelease(device);
        safeRelease(enumerator);
        if (wfx != nullptr)
        {
            CoTaskMemFree(wfx);
            wfx = nullptr;
        }
    };

    auto fail = [&](const std::string& msg) {
        cleanup();
        impl->running = false;
        if (!promiseSet)
        {
            promiseSet = true;
            ready.set_value(msg);
        }
    };

    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
    if (FAILED(hr))
        return fail(hrText("Windows audio is not available", hr));

    hr = deviceId.empty() ? enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device)
                          : enumerator->GetDevice(deviceId.c_str(), &device);
    if (FAILED(hr) || device == nullptr)
        return fail(hrText("The output device was not found (unplugged?)", hr));

    hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&captureClient));
    if (FAILED(hr))
        return fail(hrText("Could not open the output device", hr));

    hr = captureClient->GetMixFormat(&wfx);
    if (FAILED(hr) || wfx == nullptr)
        return fail(hrText("Could not read the device format", hr));

    const SampleKind kind = sampleKindFor(wfx);
    if (kind == SampleKind::Unsupported)
        return fail("Unsupported device format (" + std::to_string(wfx->wBitsPerSample) + "-bit)");

    const int deviceChannels = static_cast<int>(wfx->nChannels);
    const int outChannels = std::min(deviceChannels, 2);  // front L/R is enough for matching
    const int bytesPerSample = wfx->wBitsPerSample / 8;
    const int blockAlign = static_cast<int>(wfx->nBlockAlign);
    const int rate = static_cast<int>(wfx->nSamplesPerSec);
    if (deviceChannels < 1 || rate <= 0 || blockAlign < deviceChannels * bytesPerSample)
        return fail("Invalid device format");

    constexpr REFERENCE_TIME kBufferDuration = 2000000;  // 200 ms in 100-ns units
    hr = captureClient->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
                                   kBufferDuration, 0, wfx, nullptr);
    if (FAILED(hr))
        return fail(hrText("Could not start loopback capture on this device", hr));

    hr = captureClient->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(&capture));
    if (FAILED(hr))
        return fail(hrText("Could not start loopback capture on this device", hr));

    // Loopback only delivers packets while something renders to the device. A started stream
    // of silence keeps it running, so pauses in the recording keep their real length.
    // Optional: recording still works (with gaps squeezed out) if this fails.
    if (SUCCEEDED(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&silenceClient)))
        && SUCCEEDED(silenceClient->Initialize(AUDCLNT_SHAREMODE_SHARED, 0, kBufferDuration, 0, wfx, nullptr)))
    {
        UINT32 frames = 0;
        BYTE* buf = nullptr;
        if (SUCCEEDED(silenceClient->GetBufferSize(&frames))
            && SUCCEEDED(silenceClient->GetService(__uuidof(IAudioRenderClient), reinterpret_cast<void**>(&silenceRender)))
            && SUCCEEDED(silenceRender->GetBuffer(frames, &buf)))
        {
            silenceRender->ReleaseBuffer(frames, AUDCLNT_BUFFERFLAGS_SILENT);
            silenceClient->Start();
        }
    }

    hr = captureClient->Start();
    if (FAILED(hr))
        return fail(hrText("Could not start loopback capture on this device", hr));

    impl->sampleRate = rate;
    impl->numChannels = outChannels;
    promiseSet = true;
    ready.set_value({});

    const long long maxFrames = static_cast<long long>(impl->maxSeconds * rate);
    std::vector<float> chunk;
    std::string error;

    while (impl->running.load())
    {
        Sleep(10);

        UINT32 packet = 0;
        hr = capture->GetNextPacketSize(&packet);
        while (SUCCEEDED(hr) && packet > 0 && impl->running.load())
        {
            BYTE* data = nullptr;
            UINT32 frames = 0;
            DWORD flags = 0;
            hr = capture->GetBuffer(&data, &frames, &flags, nullptr, nullptr);
            if (FAILED(hr))
                break;

            const long long room = impl->paused.load() ? 0 : (maxFrames - impl->framesCaptured.load());
            const UINT32 take = static_cast<UINT32>(std::max<long long>(0, std::min<long long>(frames, room)));
            chunk.assign(static_cast<size_t>(take) * outChannels, 0.0f);
            float blockPeak = 0.0f;
            if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) == 0 && data != nullptr)
            {
                for (UINT32 f = 0; f < take; ++f)
                {
                    const BYTE* frame = data + static_cast<size_t>(f) * blockAlign;
                    for (int c = 0; c < outChannels; ++c)
                    {
                        const float v = readSample(frame + c * bytesPerSample, kind);
                        chunk[static_cast<size_t>(f) * outChannels + c] = v;
                        blockPeak = std::max(blockPeak, std::abs(v));
                    }
                }
            }
            capture->ReleaseBuffer(frames);

            {
                std::lock_guard<std::mutex> lock(impl->mutex);
                impl->samples.insert(impl->samples.end(), chunk.begin(), chunk.end());
            }
            impl->framesCaptured += take;
            float prev = impl->peak.load();
            while (blockPeak > prev && !impl->peak.compare_exchange_weak(prev, blockPeak)) {}

            if (impl->framesCaptured.load() >= maxFrames)
            {
                impl->stoppedByItself = true;
                impl->running = false;
                break;
            }
            hr = capture->GetNextPacketSize(&packet);
        }

        if (FAILED(hr))
        {
            error = (hr == AUDCLNT_E_DEVICE_INVALIDATED)
                        ? "The output device was unplugged or changed while recording."
                        : hrText("Recording stopped because of an audio error", hr);
            break;
        }
    }

    cleanup();
    if (!error.empty())
    {
        {
            std::lock_guard<std::mutex> lock(impl->mutex);
            impl->asyncError = error;
        }
        impl->stoppedByItself = true;
    }
    impl->running = false;
}
}  // namespace
#endif  // _WIN32

SystemAudioRecorder::SystemAudioRecorder() : impl(std::make_unique<Impl>()) {}

SystemAudioRecorder::~SystemAudioRecorder()
{
    stop();
}

bool SystemAudioRecorder::isSupported()
{
#if defined(_WIN32)
    return true;
#else
    return false;
#endif
}

std::vector<OutputDeviceInfo> SystemAudioRecorder::listOutputDevices()
{
    std::vector<OutputDeviceInfo> result;
#if defined(_WIN32)
    ComScope com;
    IMMDeviceEnumerator* enumerator = nullptr;
    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator))))
        return result;

    std::wstring defaultId;
    IMMDevice* defDevice = nullptr;
    if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &defDevice)) && defDevice != nullptr)
    {
        LPWSTR id = nullptr;
        if (SUCCEEDED(defDevice->GetId(&id)) && id != nullptr)
        {
            defaultId = id;
            CoTaskMemFree(id);
        }
        safeRelease(defDevice);
    }

    IMMDeviceCollection* collection = nullptr;
    if (SUCCEEDED(enumerator->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &collection)) && collection != nullptr)
    {
        UINT count = 0;
        collection->GetCount(&count);
        for (UINT i = 0; i < count; ++i)
        {
            IMMDevice* dev = nullptr;
            if (FAILED(collection->Item(i, &dev)) || dev == nullptr)
                continue;

            OutputDeviceInfo info;
            LPWSTR id = nullptr;
            if (SUCCEEDED(dev->GetId(&id)) && id != nullptr)
            {
                info.id = id;
                CoTaskMemFree(id);
            }

            IPropertyStore* props = nullptr;
            if (SUCCEEDED(dev->OpenPropertyStore(STGM_READ, &props)) && props != nullptr)
            {
                PROPVARIANT pv;
                PropVariantInit(&pv);
                if (SUCCEEDED(props->GetValue(kFriendlyNameKey, &pv)) && pv.vt == VT_LPWSTR && pv.pwszVal != nullptr)
                    info.name = pv.pwszVal;
                PropVariantClear(&pv);
                safeRelease(props);
            }
            if (info.name.empty())
                info.name = L"Output device " + std::to_wstring(i + 1);

            info.isDefault = (!defaultId.empty() && info.id == defaultId);
            if (!info.id.empty())
                result.push_back(std::move(info));
            safeRelease(dev);
        }
        safeRelease(collection);
    }
    safeRelease(enumerator);
#endif
    return result;
}

bool SystemAudioRecorder::start(const std::wstring& deviceId, double maxSeconds, std::string& outError)
{
    outError.clear();
#if defined(_WIN32)
    if (impl->running.load())
    {
        outError = "Already recording.";
        return false;
    }
    impl->join();
    {
        std::lock_guard<std::mutex> lock(impl->mutex);
        impl->samples.clear();
        impl->samples.shrink_to_fit();
        impl->asyncError.clear();
    }
    impl->stoppedByItself = false;
    impl->framesCaptured = 0;
    impl->peak = 0.0f;
    impl->paused = false;
    impl->sampleRate = 0;
    impl->numChannels = 0;
    impl->maxSeconds = std::max(1.0, maxSeconds);
    {
        // Reserve up front so the capture thread rarely reallocates (48 kHz stereo).
        std::lock_guard<std::mutex> lock(impl->mutex);
        impl->samples.reserve(static_cast<size_t>(std::min(impl->maxSeconds, 120.0) * 48000.0 * 2.0));
    }

    impl->running = true;
    std::promise<std::string> ready;
    auto readyFuture = ready.get_future();
    impl->thread = std::thread(captureThread, impl.get(), deviceId, std::move(ready));

    if (readyFuture.wait_for(std::chrono::seconds(8)) != std::future_status::ready)
    {
        impl->running = false;
        impl->join();
        outError = "The output device did not respond.";
        return false;
    }
    outError = readyFuture.get();
    if (!outError.empty())
    {
        impl->join();
        return false;
    }
    return true;
#else
    (void) deviceId;
    (void) maxSeconds;
    outError = "Recording the computer's output is only available on Windows.";
    return false;
#endif
}

void SystemAudioRecorder::stop()
{
    impl->running = false;
    impl->join();
}

bool SystemAudioRecorder::isRecording() const
{
    return impl->running.load();
}

void SystemAudioRecorder::setPaused(bool shouldPause)
{
    impl->paused = shouldPause;
}

bool SystemAudioRecorder::isPaused() const
{
    return impl->paused.load();
}

bool SystemAudioRecorder::hasStoppedByItself() const
{
    return impl->stoppedByItself.load();
}

std::string SystemAudioRecorder::getAsyncError() const
{
    std::lock_guard<std::mutex> lock(impl->mutex);
    return impl->asyncError;
}

double SystemAudioRecorder::getRecordedSeconds() const
{
    const int rate = impl->sampleRate.load();
    return rate > 0 ? static_cast<double>(impl->framesCaptured.load()) / rate : 0.0;
}

float SystemAudioRecorder::getAndResetPeak()
{
    return impl->peak.exchange(0.0f);
}

int SystemAudioRecorder::getSampleRate() const
{
    return impl->sampleRate.load();
}

int SystemAudioRecorder::getNumChannels() const
{
    return impl->numChannels.load();
}

std::vector<float> SystemAudioRecorder::takeSamples()
{
    std::lock_guard<std::mutex> lock(impl->mutex);
    std::vector<float> out;
    out.swap(impl->samples);
    return out;
}
}  // namespace sf
