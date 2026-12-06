#include "../plugin/Source/CaptureGain.h"

#include <cmath>
#include <iostream>

namespace
{
constexpr int rate = 48000;
constexpr int windowSize = rate / 50;

float amplitude(float db) { return std::pow(10.0f, db / 20.0f); }

void addWindows(sf::CaptureGain& take, float peak, int windows)
{
    for (int i = 0; i < windowSize * windows; ++i)
        take.addFrame(peak);
}

bool expectNear(const char* label, float value, float expected, float tolerance = 0.0001f)
{
    if (std::abs(value - expected) <= tolerance)
        return true;
    std::cerr << label << ": got " << value << ", expected " << expected << '\n';
    return false;
}
}

int main()
{
    bool ok = true;
    sf::CaptureGain quiet(rate);
    const auto quietLevel = amplitude(-36.5f);
    addWindows(quiet, quietLevel, 10);
    ok &= expectNear("quiet take boost", quiet.gain(), amplitude(18.0f));
    addWindows(quiet, 0.0f, 100);
    addWindows(quiet, amplitude(-72.0f), 100);
    ok &= expectNear("pauses and low noise do not change boost", quiet.gain(), amplitude(18.0f));
    addWindows(quiet, amplitude(-20.0f), 4);
    ok &= expectNear("normal-level passages prevent boost", quiet.gain(), 1.0f);

    sf::CaptureGain veryQuiet(rate);
    addWindows(veryQuiet, amplitude(-50.0f), 10);
    ok &= expectNear("maximum boost", veryQuiet.gain(), amplitude(24.0f));
    veryQuiet.addFrame(0.6f);
    ok &= expectNear("peak in partial window limits boost", veryQuiet.gain() * 0.6f, amplitude(-2.0f));
    veryQuiet.addFrame(0.98f);
    ok &= expectNear("hot peak is neither clipped nor turned down", veryQuiet.gain(), 1.0f);

    sf::CaptureGain nearSilence(rate);
    addWindows(nearSilence, amplitude(-62.0f), 100);
    ok &= expectNear("noise floor", nearSilence.gain(), 1.0f);
    nearSilence.addFrame(0.15f);
    addWindows(nearSilence, 0.0f, 10);
    ok &= expectNear("isolated click", nearSilence.gain(), 1.0f);

    sf::CaptureGain shortTake(rate);
    addWindows(shortTake, quietLevel, 1);
    ok &= expectNear("single active window", shortTake.gain(), 1.0f);

    if (ok)
        std::cout << "OK: standalone recording auto-gain decisions\n";
    return ok ? 0 : 1;
}
