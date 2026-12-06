#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace sf
{
class CaptureGain
{
public:
    explicit CaptureGain(double sampleRate)
        : windowSize(std::max(1, static_cast<int>(std::lround(sampleRate * 0.020)))) {}

    void addFrame(float loudestChannel) noexcept
    {
        takePeak = std::max(takePeak, loudestChannel);
        energy += static_cast<double>(loudestChannel) * loudestChannel;
        if (++frames != windowSize)
            return;

        const auto meanSquare = energy / windowSize;
        // Count only active 20 ms windows. Measuring the loudest channel per
        // frame avoids underestimating takes on endpoints with unused channels.
        if (meanSquare >= 3.16227766e-6) // -55 dBFS RMS
        {
            const auto upperDb = std::ceil(10.0 * std::log10(meanSquare));
            const auto bin = static_cast<std::size_t>(std::clamp(upperDb, -55.0, 0.0) + 55.0);
            ++histogram[bin];
            ++activeWindows;
        }
        frames = 0;
        energy = 0;
    }

    float gain() const noexcept
    {
        if (activeWindows < 2)
            return 1.0f;

        // The upper quartile of the active level resists quiet tails and gaps
        // without using the single loudest transient to judge typical level.
        auto rank = activeWindows - activeWindows / 4;
        for (auto bin = 0u; bin < histogram.size(); ++bin)
        {
            if (rank > histogram[bin])
            {
                rank -= histogram[bin];
                continue;
            }
            const int typicalDb = static_cast<int>(bin) - 55;
            if (typicalDb >= -24)
                break;
            const float rmsGain = std::pow(10.0f, static_cast<float>(std::min(24, -18 - typicalDb)) / 20.0f);
            const float peakGain = 0.7943282f / takePeak; // -2 dBFS sample-peak ceiling
            const float boost = std::min(rmsGain, peakGain);
            return boost >= 1.1220185f ? boost : 1.0f; // Skip changes under 1 dB.
        }
        return 1.0f;
    }

private:
    const int windowSize;
    int frames = 0;
    double energy = 0;
    float takePeak = 0;
    std::array<std::uint64_t, 56> histogram {};
    std::uint64_t activeWindows = 0;
};
}
