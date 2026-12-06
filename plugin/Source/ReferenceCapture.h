#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace sf
{
struct CaptureEndpoint { juce::String id, name; };
struct CaptureSnapshot
{
    bool active = false, finishing = false;
    float level = 0;
    double seconds = 0;
    juce::String source, error;
    juce::File completedFile;
    juce::uint64 generation = 0;
    std::vector<std::pair<float, float>> waveform;
};

class ReferenceCapture
{
public:
    ~ReferenceCapture();
    bool start(bool loopback, const juce::String& endpointId);
    void stop() noexcept;
    void prepare(double rate, int channels) noexcept;
    void tap(const juce::AudioBuffer<float>& input) noexcept;
    bool busy() const noexcept { return running.load(std::memory_order_acquire); }
    CaptureSnapshot snapshot() const;
    static std::vector<CaptureEndpoint> endpoints();

private:
    enum Gate : unsigned { closed = 0, accepting = 1, writing = 2 };
    enum class InputError { none, overrun, changed };
    void run(bool loopback, juce::String endpointId, double rate, int channels);

    // The gate is also a producer lifetime fence: stop disarms new callbacks but
    // the consumer must drain the last block before it can finish or reset the ring.
    std::atomic<unsigned> gate { closed };
    std::atomic<bool> running { false }, stopRequested { false };
    std::atomic<InputError> inputError { InputError::none };
    std::atomic<double> hostRate { 0.0 };
    std::atomic<int> hostChannels { 0 };
    static constexpr int ringSize = 1 << 19;
    static constexpr int ringMask = ringSize - 1;
    juce::AudioBuffer<float> ring;
    std::atomic<unsigned> readFrame { 0 }, writeFrame { 0 };
    double captureRate = 0;
    int captureChannels = 0;
    std::thread worker;
    mutable std::mutex snapshotMutex;
    CaptureSnapshot current;
};
}
