// zhimiao/core/include/zhimiao/wav.h
// Minimal WAV (RIFF) decoder: PCM 8/16/24/32-bit int and 32-bit float,
// multi-channel downmixed to mono.
#pragma once

#include <string>
#include <vector>

namespace zhimiao {

struct WavData {
    std::vector<float> samples;  // mono, normalized to [-1, 1]
    int sample_rate = 0;
    int channels = 0;
    int bits_per_sample = 0;
};

bool load_wav_file(const char* path, WavData& out, std::string& err);

}  // namespace zhimiao
