#include "ReferenceCapture.h"
#include "CaptureGain.h"
#include "LibraryFolderScan.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>

#if JUCE_WINDOWS
 #include <windows.h>
 #include <mmdeviceapi.h>
 #include <audioclient.h>
 #include <functiondiscoverykeys_devpkey.h>
 #include <wrl/client.h>
#endif

namespace sf
{
namespace
{
using namespace std::chrono_literals;
constexpr int writeBlock = 4096;
constexpr size_t peakLimit = 1024;
constexpr float usableLevel = 0.00001f;

struct TakeWriter
{
    TakeWriter(double sampleRate, int numChannels, bool autoGain) : rate(sampleRate), channels(numChannels)
    {
        if (autoGain)
            gainAnalysis.emplace(rate);
    }
    ~TakeWriter()
    {
        writer.reset();
        if (!saved && file != juce::File())
            file.deleteFile();
    }

    juce::String open()
    {
        auto dir = sd::referenceTakesDirectory();
        if (dir.createDirectory().failed())
            return "Could not create the reference takes folder.";
        file = dir.getChildFile("Take " + juce::Time::getCurrentTime().formatted("%Y-%m-%d %H-%M-%S")
                                + " " + juce::Uuid().toString() + ".wav");
        auto stream = file.createOutputStream();
        if (stream == nullptr || !stream->openedOk())
            return "Could not open a WAV to record into.";
        juce::WavAudioFormat format;
        writer.reset(format.createWriterFor(stream.get(), rate, static_cast<unsigned>(channels), 24, {}, 0));
        if (writer == nullptr)
            return "Could not create the recording WAV.";
        output = stream.release();
        binSize = static_cast<juce::int64>(juce::jmax(1.0, std::round(rate / 100.0)));
        peaks.reserve(peakLimit);
        return {};
    }

    juce::String append(const juce::AudioBuffer<float>& block, int start, int count)
    {
        // Stay within the standard RIFF size limit rather than silently wrapping it.
        if ((frames + count) * channels * 3 > 0xffff0000LL)
            return "Recording exceeded the WAV size limit.";
        float chunkLevel = 0;
        for (int i = start; i < start + count; ++i)
        {
            float framePeak = 0;
            for (int ch = 0; ch < channels; ++ch)
            {
                const float sample = block.getSample(ch, i);
                if (!std::isfinite(sample))
                    return "Recording contains invalid audio samples.";
                low = juce::jmin(low, sample);
                high = juce::jmax(high, sample);
                framePeak = juce::jmax(framePeak, std::abs(sample));
            }
            chunkLevel = juce::jmax(chunkLevel, framePeak);
            if (gainAnalysis)
                gainAnalysis->addFrame(framePeak);
            if (++binFrames == binSize)
            {
                peaks.emplace_back(low, high);
                binFrames = 0;
                low = high = 0;
                if (peaks.size() == peakLimit)
                {
                    for (size_t j = 0; j < peakLimit / 2; ++j)
                        peaks[j] = { juce::jmin(peaks[2 * j].first, peaks[2 * j + 1].first),
                                     juce::jmax(peaks[2 * j].second, peaks[2 * j + 1].second) };
                    peaks.resize(peakLimit / 2);
                    binSize *= 2;
                }
            }
        }
        level = juce::jmax(chunkLevel, level * std::exp(-static_cast<float>(count / (rate * 0.15))));
        audible = audible || chunkLevel >= usableLevel;
        if (!writer->writeFromAudioSampleBuffer(block, start, count))
            return "Could not write the recording WAV (check free disk space).";
        frames += count;
        return {};
    }

    juce::String finish()
    {
        if (!audible)
            return "No usable audio was recorded. Check that the selected source is playing.";
        if (!writer->flush())
            return "Could not finalize the recording WAV.";
        output->flush();
        if (output->getStatus().failed())
            return "Could not save the recording WAV (check free disk space).";
        writer.reset();
        saved = true;
        const float gain = gainAnalysis ? gainAnalysis->gain() : 1.0f;
        if (gain > 1.0f && saveWithGain(gain))
        {
            for (auto& range : peaks)
            {
                range.first *= gain;
                range.second *= gain;
            }
            low *= gain;
            high *= gain;
        }
        return {};
    }

    bool saveWithGain(float gain) const
    {
        // Rewrite only boosted takes in bounded blocks, keeping the raw WAV
        // intact if the extra write cannot be completed.
        juce::TemporaryFile temp(file, juce::TemporaryFile::useHiddenFile);
        juce::WavAudioFormat format;
        auto input = file.createInputStream();
        if (!input)
            return false;
        std::unique_ptr<juce::AudioFormatReader> reader(format.createReaderFor(input.release(), true));
        if (!reader || reader->lengthInSamples != frames || reader->numChannels != static_cast<unsigned>(channels))
            return false;
        auto stream = temp.getFile().createOutputStream();
        if (!stream || !stream->openedOk())
            return false;
        std::unique_ptr<juce::AudioFormatWriter> boosted(format.createWriterFor(
            stream.get(), rate, static_cast<unsigned>(channels), 24, {}, 0));
        if (!boosted)
            return false;
        auto* boostedOutput = stream.release();
        juce::AudioBuffer<float> block(channels, writeBlock);
        for (juce::int64 offset = 0; offset < frames;)
        {
            const int count = static_cast<int>(juce::jmin<juce::int64>(writeBlock, frames - offset));
            if (!reader->read(block.getArrayOfWritePointers(), channels, offset, count))
                return false;
            block.applyGain(0, count, gain);
            if (!boosted->writeFromAudioSampleBuffer(block, 0, count))
                return false;
            offset += count;
        }
        if (!boosted->flush())
            return false;
        boostedOutput->flush();
        if (boostedOutput->getStatus().failed())
            return false;
        boosted.reset();
        reader.reset();
        return temp.overwriteTargetFileWithTemporary();
    }

    void describe(CaptureSnapshot& out, bool signalNow) const
    {
        out.level = signalNow ? level : 0.0f;
        out.seconds = static_cast<double>(frames) / rate;
        out.waveform = peaks;
        if (binFrames != 0)
            out.waveform.emplace_back(low, high);
    }

    const double rate;
    const int channels;
    juce::File file;
    std::unique_ptr<juce::AudioFormatWriter> writer;
    juce::FileOutputStream* output = nullptr; // owned by writer
    juce::int64 frames = 0, binSize = 1, binFrames = 0;
    std::vector<std::pair<float, float>> peaks;
    std::optional<CaptureGain> gainAnalysis;
    float low = 0, high = 0, level = 0;
    bool audible = false, saved = false;
};

#if JUCE_WINDOWS
using Microsoft::WRL::ComPtr;
struct ComApartment
{
    HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    ~ComApartment() { if (SUCCEEDED(result)) CoUninitialize(); }
    bool valid() const { return SUCCEEDED(result) || result == RPC_E_CHANGED_MODE; }
};
struct TaskMemDeleter { void operator()(void* p) const { CoTaskMemFree(p); } };

ComPtr<IMMDeviceEnumerator> enumerator()
{
    ComPtr<IMMDeviceEnumerator> devices;
    CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&devices));
    return devices;
}

juce::String deviceName(IMMDevice& device)
{
    ComPtr<IPropertyStore> props;
    if (SUCCEEDED(device.OpenPropertyStore(STGM_READ, &props)))
    {
        PROPVARIANT value {};
        const auto hr = props->GetValue(PKEY_Device_FriendlyName, &value);
        const auto name = SUCCEEDED(hr) && value.vt == VT_LPWSTR && value.pwszVal != nullptr
                            ? juce::String(value.pwszVal) : juce::String();
        PropVariantClear(&value);
        if (name.isNotEmpty())
            return name;
    }
    return "Windows playback device";
}

class Loopback
{
public:
    ~Loopback() { if (started) client->Stop(); }

    juce::String open(const juce::String& endpointId)
    {
        if (!com.valid())
            return "Could not initialize Windows audio capture.";
        auto devices = enumerator();
        if (!devices)
            return "Could not enumerate Windows playback devices.";
        ComPtr<IMMDevice> device;
        const auto hr = endpointId.isEmpty()
            ? devices->GetDefaultAudioEndpoint(eRender, eConsole, &device)
            : devices->GetDevice(endpointId.toWideCharPointer(), &device);
        DWORD state = 0;
        if (FAILED(hr) || FAILED(device->GetState(&state)) || state != DEVICE_STATE_ACTIVE)
            return "The selected Windows playback device is unavailable.";
        source = deviceName(*device.Get());
        if (FAILED(device->Activate(__uuidof(IAudioClient), CLSCTX_INPROC_SERVER, nullptr,
                                    reinterpret_cast<void**>(client.GetAddressOf()))))
            return "Could not open WASAPI loopback for " + source + ".";

        WAVEFORMATEX* raw = nullptr;
        if (FAILED(client->GetMixFormat(&raw)))
            return "Could not read the playback device's audio format.";
        std::unique_ptr<WAVEFORMATEX, TaskMemDeleter> format(raw);
        auto tag = format->wFormatTag;
        if (tag == WAVE_FORMAT_EXTENSIBLE && format->cbSize >= sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX))
        {
            const auto& sub = reinterpret_cast<const WAVEFORMATEXTENSIBLE&>(*format).SubFormat;
            const GUID pcm { WAVE_FORMAT_PCM, 0, 0x0010, { 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71 } };
            const GUID ieee { WAVE_FORMAT_IEEE_FLOAT, 0, 0x0010, { 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71 } };
            tag = sub == pcm ? WAVE_FORMAT_PCM : sub == ieee ? WAVE_FORMAT_IEEE_FLOAT : WAVE_FORMAT_UNKNOWN;
        }
        rate = format->nSamplesPerSec;
        channels = format->nChannels;
        bytes = format->wBitsPerSample / 8;
        floating = tag == WAVE_FORMAT_IEEE_FLOAT && bytes == 4;
        if ((!floating && (tag != WAVE_FORMAT_PCM || bytes < 2 || bytes > 4))
            || channels < 1 || channels > 32 || rate <= 0 || format->nBlockAlign != channels * bytes)
            return "The playback device's mix format is unsupported.";
        if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, 0, 0, format.get(), nullptr))
            || FAILED(client->GetService(IID_PPV_ARGS(&capture))))
            return "Could not initialize WASAPI loopback for " + source + ".";
        return {};
    }

    bool start() { return started = SUCCEEDED(client->Start()); }

    juce::String drain(TakeWriter& take, juce::AudioBuffer<float>& block, const std::atomic<bool>& stop)
    {
        while (!stop.load(std::memory_order_acquire))
        {
            UINT32 packet = 0;
            if (FAILED(capture->GetNextPacketSize(&packet)))
                return "The Windows playback device stopped responding.";
            if (packet == 0)
                break;
            BYTE* audio = nullptr;
            UINT32 frames = 0;
            DWORD flags = 0;
            if (FAILED(capture->GetBuffer(&audio, &frames, &flags, nullptr, nullptr)))
                return "Could not read the Windows playback stream.";
            juce::String error;
            if ((flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0 && take.audible)
                error = "The Windows playback stream dropped audio. Record the take again.";
            const bool silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || audio == nullptr;
            for (UINT32 i = 0; i < frames && error.isEmpty();)
            {
                const int count = static_cast<int>(juce::jmin(frames - i, static_cast<UINT32>(block.getNumSamples())));
                if (silent)
                    block.clear(0, count);
                else
                    for (int ch = 0; ch < channels; ++ch)
                    {
                        auto* dst = block.getWritePointer(ch);
                        for (int j = 0; j < count; ++j)
                            dst[j] = decode(audio + ((static_cast<size_t>(i) + static_cast<size_t>(j))
                                                       * static_cast<size_t>(channels) + static_cast<size_t>(ch))
                                                      * static_cast<size_t>(bytes));
                    }
                error = take.append(block, 0, count);
                i += static_cast<UINT32>(count);
            }
            if (FAILED(capture->ReleaseBuffer(frames)) && error.isEmpty())
                error = "Could not release the Windows playback packet.";
            if (error.isNotEmpty())
                return error;
        }
        return {};
    }

    double rate = 0;
    int channels = 0;
    juce::String source;

private:
    float decode(const BYTE* sample) const noexcept
    {
        if (floating)
        {
            float value;
            std::memcpy(&value, sample, sizeof(value));
            return value;
        }
        if (bytes == 2)
            return static_cast<float>(juce::ByteOrder::littleEndianShort(sample) >= 0x8000
                ? static_cast<int>(juce::ByteOrder::littleEndianShort(sample)) - 0x10000
                : juce::ByteOrder::littleEndianShort(sample)) / 32768.0f;
        if (bytes == 3)
            return static_cast<float>(juce::ByteOrder::littleEndian24Bit(sample)) / 8388608.0f;
        juce::int32 value;
        std::memcpy(&value, sample, sizeof(value));
        return static_cast<float>(value) / 2147483648.0f;
    }

    ComApartment com;
    ComPtr<IAudioClient> client;
    ComPtr<IAudioCaptureClient> capture;
    int bytes = 0;
    bool floating = false, started = false;
};
#endif
}

ReferenceCapture::~ReferenceCapture()
{
    stop();
    if (worker.joinable())
        worker.join();
}

std::vector<CaptureEndpoint> ReferenceCapture::endpoints()
{
    std::vector<CaptureEndpoint> result;
#if JUCE_WINDOWS
    ComApartment com;
    if (!com.valid())
        return result;
    auto devices = enumerator();
    if (!devices)
        return result;
    ComPtr<IMMDevice> defaultDevice;
    if (SUCCEEDED(devices->GetDefaultAudioEndpoint(eRender, eConsole, &defaultDevice)))
        result.push_back({ {}, deviceName(*defaultDevice.Get()) });
    ComPtr<IMMDeviceCollection> collection;
    UINT count = 0;
    if (SUCCEEDED(devices->EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE, &collection))
        && SUCCEEDED(collection->GetCount(&count)))
        for (UINT i = 0; i < count; ++i)
        {
            ComPtr<IMMDevice> device;
            LPWSTR id = nullptr;
            if (SUCCEEDED(collection->Item(i, &device)) && SUCCEEDED(device->GetId(&id)))
            {
                std::unique_ptr<wchar_t, TaskMemDeleter> ownedId(id);
                result.push_back({ juce::String(id), deviceName(*device.Get()) });
            }
        }
#endif
    return result;
}

CaptureSnapshot ReferenceCapture::snapshot() const
{
    const std::lock_guard lock(snapshotMutex);
    auto copy = current;
    if (copy.active && stopRequested.load(std::memory_order_acquire))
    {
        copy.active = false;
        copy.finishing = true;
    }
    return copy;
}

bool ReferenceCapture::start(bool loopback, const juce::String& endpointId)
{
    if (busy())
        return false;
    if (worker.joinable())
        worker.join();
    const std::lock_guard lock(snapshotMutex);
    const auto generation = current.generation + 1;
    current = {};
    current.generation = generation;
    current.source = loopback ? "Windows playback" : "Track input";
    captureChannels = hostChannels.load(std::memory_order_acquire);
    captureRate = hostRate.load(std::memory_order_acquire);
    if (!loopback && (captureChannels < 1 || captureChannels > 2 || captureRate <= 0.0))
    {
        current.error = "No track input is available. Insert the Sound Detox CLAP after your synth.";
        return false;
    }
    try
    {
        if (!loopback)
            ring.setSize(captureChannels, ringSize);
        readFrame.store(0, std::memory_order_relaxed);
        writeFrame.store(0, std::memory_order_relaxed);
        inputError.store(InputError::none, std::memory_order_relaxed);
        stopRequested.store(false, std::memory_order_release);
        current.active = true;
        running.store(true, std::memory_order_release);
        worker = std::thread(&ReferenceCapture::run, this, loopback, endpointId, captureRate, captureChannels);
        if (!loopback)
            gate.store(accepting, std::memory_order_release);
        return true;
    }
    catch (const std::exception&)
    {
        running.store(false, std::memory_order_release);
        current.active = false;
        current.error = "Could not allocate resources for recording.";
        return false;
    }
}

void ReferenceCapture::stop() noexcept
{
    gate.fetch_and(~accepting, std::memory_order_acq_rel);
    stopRequested.store(true, std::memory_order_release);
}

void ReferenceCapture::prepare(double rate, int channels) noexcept
{
    hostRate.store(rate, std::memory_order_release);
    hostChannels.store(channels, std::memory_order_release);
    if ((gate.load(std::memory_order_acquire) & accepting) != 0)
    {
        inputError.store(InputError::changed, std::memory_order_release);
        stop();
    }
}

void ReferenceCapture::tap(const juce::AudioBuffer<float>& input) noexcept
{
    unsigned expected = accepting;
    if (!gate.compare_exchange_strong(expected, accepting | writing, std::memory_order_acquire))
        return;
    const auto end = writeFrame.load(std::memory_order_relaxed);
    const auto begin = readFrame.load(std::memory_order_acquire);
    const auto count = static_cast<unsigned>(input.getNumSamples());
    if (input.getNumChannels() < captureChannels || hostChannels.load(std::memory_order_acquire) != captureChannels
        || hostRate.load(std::memory_order_acquire) != captureRate)
        inputError.store(InputError::changed, std::memory_order_release);
    else if (count > static_cast<unsigned>(ringSize) - (end - begin))
        inputError.store(InputError::overrun, std::memory_order_release);
    else if (count != 0)
    {
        const int offset = static_cast<int>(end & ringMask);
        const int first = juce::jmin(ringSize - offset, static_cast<int>(count));
        for (int ch = 0; ch < captureChannels; ++ch)
        {
            ring.copyFrom(ch, offset, input, ch, 0, first);
            if (first < static_cast<int>(count))
                ring.copyFrom(ch, 0, input, ch, first, static_cast<int>(count) - first);
        }
        writeFrame.store(end + count, std::memory_order_release);
    }
    if (inputError.load(std::memory_order_relaxed) != InputError::none)
        stop();
    gate.fetch_and(~writing, std::memory_order_release);
}

void ReferenceCapture::run(bool loopback, juce::String endpointId, double rate, int channels)
{
    juce::String error;
    juce::File completed;
    try
    {
#if JUCE_WINDOWS
        std::optional<Loopback> playback;
        if (loopback)
        {
            playback.emplace();
            error = playback->open(endpointId);
            if (error.isEmpty())
            {
                rate = playback->rate;
                channels = playback->channels;
                const std::lock_guard lock(snapshotMutex);
                current.source = playback->source;
            }
        }
#else
        juce::ignoreUnused(endpointId);
        if (loopback)
            error = "System audio capture requires Windows.";
#endif
        TakeWriter take(rate, channels, loopback);
        if (error.isEmpty())
            error = take.open();
#if JUCE_WINDOWS
        if (error.isEmpty() && playback && !stopRequested.load(std::memory_order_acquire) && !playback->start())
            error = "Could not start WASAPI loopback.";
        juce::AudioBuffer<float> block(juce::jmax(1, channels), writeBlock);
#endif
        auto lastUpdate = std::chrono::steady_clock::now();
        auto lastAudio = lastUpdate;
        while (error.isEmpty())
        {
            const bool stopping = stopRequested.load(std::memory_order_acquire);
            const auto before = take.frames;
            if (loopback)
            {
                if (stopping)
                    break;
#if JUCE_WINDOWS
                error = playback->drain(take, block, stopRequested);
#endif
            }
            else
            {
                const bool producerDone = stopping && gate.load(std::memory_order_acquire) == closed;
                const auto inputStatus = inputError.load(std::memory_order_acquire);
                if (inputStatus == InputError::overrun)
                    error = "Recording could not keep up with the track input. Record the take again.";
                else if (inputStatus == InputError::changed)
                    error = "The host changed or stopped the track input during recording.";
                if (error.isNotEmpty())
                    break;
                const auto begin = readFrame.load(std::memory_order_relaxed);
                const auto end = writeFrame.load(std::memory_order_acquire);
                if (end != begin)
                {
                    const int start = static_cast<int>(begin & ringMask);
                    const int count = juce::jmin(ringSize - start, writeBlock, static_cast<int>(end - begin));
                    error = take.append(ring, start, count);
                    readFrame.store(begin + static_cast<unsigned>(count), std::memory_order_release);
                }
                else if (producerDone)
                    break;
            }
            const auto now = std::chrono::steady_clock::now();
            if (take.frames != before)
                lastAudio = now;
            if (now - lastUpdate >= 30ms)
            {
                const std::lock_guard lock(snapshotMutex);
                take.describe(current, now - lastAudio < 150ms);
                lastUpdate = now;
            }
            if (take.frames == before)
                std::this_thread::sleep_for(5ms);
        }
#if JUCE_WINDOWS
        playback.reset();
#endif
        if (error.isEmpty())
            error = take.finish();
        if (error.isEmpty())
        {
            completed = take.file;
            const std::lock_guard lock(snapshotMutex);
            take.describe(current, false);
        }
    }
    catch (const std::exception&)
    {
        error = "Recording failed while processing audio or writing the WAV.";
    }
    {
        // Serialize with start: a worker that fails immediately must not close
        // the gate before start has finished arming it.
        const std::lock_guard lock(snapshotMutex);
        stop();
    }
    while (gate.load(std::memory_order_acquire) != closed)
        std::this_thread::sleep_for(1ms);
    const std::lock_guard lock(snapshotMutex);
    current.active = current.finishing = false;
    current.level = 0;
    current.error = error;
    current.completedFile = completed;
    running.store(false, std::memory_order_release);
}
}
