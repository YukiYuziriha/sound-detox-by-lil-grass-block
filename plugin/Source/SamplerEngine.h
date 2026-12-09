#pragma once

#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>

namespace sf
{
// Immutable stereo audio shared between the loader thread and the audio thread.
struct SamplerSound
{
    juce::AudioBuffer<float> data; // 2 channels
    double sampleRate { 48000.0 };
};

// Small repitch sampler: MIDI note -> playback-rate change of the current sound. Gated voices with short ramps.
// The audio thread never allocates or blocks; sounds are swapped through a try-lock and old buffers stay
// alive in the owner's cache so a voice never frees the last reference on the audio thread.
class SamplerEngine
{
public:
    void prepare(double outputRate)
    {
        outRate = outputRate > 0.0 ? outputRate : 48000.0;
        attackStep = static_cast<float>(1.0 / (0.002 * outRate));
        releaseStep = static_cast<float>(1.0 / (0.015 * outRate));
        for (auto& v : voices)
            v = {};
    }

    void setSound(std::shared_ptr<const SamplerSound> s, int rootNote)
    {
        const juce::SpinLock::ScopedLockType lock(soundLock);
        pending = std::move(s);
        pendingRoot = rootNote;
        soundChanged.store(true, std::memory_order_release);
    }

    void allNotesOff() { panic.store(true, std::memory_order_release); }

    bool isActive() const
    {
        for (const auto& v : voices)
            if (v.active)
                return true;
        return false;
    }

    // Adds the sampler output on top of `out`.
    void process(const juce::MidiBuffer& midi, juce::AudioBuffer<float>& out, int numSamples)
    {
        if (soundChanged.load(std::memory_order_acquire))
        {
            const juce::SpinLock::ScopedTryLockType lock(soundLock);
            if (lock.isLocked())
            {
                current = pending;
                currentRoot = pendingRoot;
                soundChanged.store(false, std::memory_order_release);
            }
        }
        if (panic.exchange(false, std::memory_order_acq_rel))
            for (auto& v : voices)
                v.releasing = v.active;

        int pos = 0;
        for (const auto meta : midi)
        {
            const int at = juce::jlimit(pos, numSamples, meta.samplePosition);
            render(out, pos, at);
            pos = at;
            const auto msg = meta.getMessage();
            if (msg.isNoteOn())
                noteOn(msg.getNoteNumber(), msg.getFloatVelocity());
            else if (msg.isNoteOff())
                noteOff(msg.getNoteNumber());
            else if (msg.isAllNotesOff() || msg.isAllSoundOff())
                for (auto& v : voices)
                    v.releasing = v.active;
        }
        render(out, pos, numSamples);
    }

private:
    struct Voice
    {
        std::shared_ptr<const SamplerSound> sound;
        bool active { false }, releasing { false };
        int note { 0 };
        double pos { 0.0 }, rate { 1.0 };
        float level { 0.0f }, gain { 1.0f };
    };

    void noteOn(int note, float velocity)
    {
        if (current == nullptr || current->data.getNumSamples() < 2)
            return;
        Voice* slot = nullptr;
        for (auto& v : voices)
            if (!v.active) { slot = &v; break; }
        if (slot == nullptr) // steal the quietest voice
        {
            slot = &voices[0];
            for (auto& v : voices)
                if (v.level < slot->level)
                    slot = &v;
        }
        slot->sound = current;
        slot->active = true;
        slot->releasing = false;
        slot->note = note;
        slot->pos = 0.0;
        slot->level = 0.0f;
        slot->gain = velocity;
        slot->rate = std::pow(2.0, (note - currentRoot) / 12.0) * current->sampleRate / outRate;
    }

    void noteOff(int note)
    {
        for (auto& v : voices)
            if (v.active && !v.releasing && v.note == note)
                v.releasing = true;
    }

    void render(juce::AudioBuffer<float>& out, int from, int to)
    {
        const int channels = out.getNumChannels();
        if (to <= from || channels == 0)
            return;
        for (auto& v : voices)
        {
            if (!v.active)
                continue;
            const auto* l = v.sound->data.getReadPointer(0);
            const auto* r = v.sound->data.getReadPointer(1);
            const int last = v.sound->data.getNumSamples() - 1;
            for (int i = from; i < to; ++i)
            {
                const int i0 = static_cast<int>(v.pos);
                if (i0 >= last || (v.releasing && v.level <= 0.0f))
                {
                    v.active = false;
                    break;
                }
                const float frac = static_cast<float>(v.pos - i0);
                v.level = v.releasing ? juce::jmax(0.0f, v.level - releaseStep) : juce::jmin(1.0f, v.level + attackStep);
                const float g = v.level * v.gain;
                const float sl = (l[i0] + (l[i0 + 1] - l[i0]) * frac) * g;
                const float sr = (r[i0] + (r[i0 + 1] - r[i0]) * frac) * g;
                if (channels == 1)
                    out.addSample(0, i, 0.5f * (sl + sr));
                else
                {
                    out.addSample(0, i, sl);
                    out.addSample(1, i, sr);
                }
                v.pos += v.rate;
            }
            if (!v.active)
                v.sound.reset(); // cache in the owner keeps the buffer alive
        }
    }

    static constexpr int kVoices = 16;
    std::array<Voice, kVoices> voices;
    double outRate { 48000.0 };
    float attackStep { 0.01f }, releaseStep { 0.002f };

    juce::SpinLock soundLock;
    std::shared_ptr<const SamplerSound> pending, current;
    int pendingRoot { 60 }, currentRoot { 60 };
    std::atomic<bool> soundChanged { false }, panic { false };
};
} // namespace sf
