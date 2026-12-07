#pragma once

// Records what the computer is playing (WASAPI loopback on an output device).
// Windows only: isSupported() is false elsewhere and every call is a no-op. The editor shows the
// "Record PC Audio" button only in the Windows desktop app (see PluginEditor.cpp).
//
// Plain C++ on purpose: the Windows implementation includes <windows.h> / COM headers, which
// stay out of the JUCE translation units.

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace sf
{
struct OutputDeviceInfo
{
    std::wstring id;    // IMMDevice id; empty = the current default output
    std::wstring name;  // friendly name, e.g. "Speakers (Realtek(R) Audio)"
    bool isDefault { false };
};

class SystemAudioRecorder
{
public:
    SystemAudioRecorder();
    ~SystemAudioRecorder();  // stops a running capture

    static bool isSupported();
    // Active output (render) devices; the default one is flagged. Empty on error / non-Windows.
    static std::vector<OutputDeviceInfo> listOutputDevices();

    // Starts capturing on a background thread. deviceId empty = default output device.
    // Blocks until the device is open (or failed); on failure returns false with outError set.
    bool start(const std::wstring& deviceId, double maxSeconds, std::string& outError);
    // Stops and joins the capture thread. Safe to call when not recording.
    void stop();

    bool isRecording() const;
    // Paused: the device stays open, but nothing is added to the recording.
    void setPaused(bool shouldPause);
    bool isPaused() const;
    // True once the capture thread ended by itself (max length reached or device error).
    bool hasStoppedByItself() const;
    std::string getAsyncError() const;  // device error that ended the capture, if any

    double getRecordedSeconds() const;
    float getAndResetPeak();  // peak level (0..1) since the last call, for a level read-out

    // Valid after stop(): interleaved float samples.
    int getSampleRate() const;
    int getNumChannels() const;
    std::vector<float> takeSamples();

    struct Impl;  // public only so the capture thread function in the .cpp can name it

private:
    std::unique_ptr<Impl> impl;
};
}  // namespace sf
