// zhimiao/core/include/zhimiao/wav.h
// 极简 WAV (RIFF) 解码器：PCM 8/16/24/32-bit int 与 IEEE float32，
// 多声道自动混合为单声道，整型样本归一化到 [-1, 1]。
// 两种输入方式：文件路径（桌面工具）或内存字节（移动端 rawfile / 文件选择器）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zhimiao {

struct WavData {
    std::vector<float> samples;  // mono, normalized to [-1, 1]
    int sample_rate = 0;
    int channels = 0;
    int bits_per_sample = 0;
};

// 从文件解码（内部读入内存后走 load_wav_memory）
bool load_wav_file(const char* path, WavData& out, std::string& err);

// 从内存字节解码（RIFF/WAVE 完整文件内容，不复制输入缓冲）
bool load_wav_memory(const uint8_t* data, size_t byte_count, WavData& out, std::string& err);

}  // namespace zhimiao
