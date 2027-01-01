// zhimiao/core/src/wav.cpp
//
// 极简 WAV (RIFF) 解码器：
//   支持 PCM 8/16/24/32 位整型与 IEEE float32；
//   多声道自动混合为单声道（取平均）；
//   整型样本归一化到 [-1, 1]（除以对应位深的最大值）。
// 输出归一化与 Meow 原版 App 的 AudioRecord/文件导入路径一致（16 bit -> float）。
// 解析逻辑统一在 parse_wav_buffer（内存缓冲），文件/内存两种入口共享。
#include "zhimiao/wav.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace zhimiao {

namespace {

// 小端读取工具（RIFF 规定所有字段为小端）
uint32_t read_u32_le(const uint8_t* bytes) {
    return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
           (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
}
uint16_t read_u16_le(const uint8_t* bytes) {
    return static_cast<uint16_t>(bytes[0]) | (static_cast<uint16_t>(bytes[1]) << 8);
}

// 解析完整 WAV 文件缓冲。buffer 必须在调用期间保持有效（本函数不复制输入）。
bool parse_wav_buffer(const uint8_t* buffer_start, size_t buffer_size, WavData& out,
                      std::string& err) {
    const uint8_t* buffer_end = buffer_start + buffer_size;
    if (buffer_size < 12 || std::memcmp(buffer_start, "RIFF", 4) != 0 ||
        std::memcmp(buffer_start + 8, "WAVE", 4) != 0) {
        err = "not a RIFF/WAVE file";
        return false;
    }

    bool fmt_chunk_found = false;
    uint16_t audio_format = 0;
    uint16_t channel_count = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* data_chunk = nullptr;
    size_t data_chunk_size = 0;

    // 逐块遍历 RIFF chunk 列表（fmt / data / 其他可忽略块）
    const uint8_t* chunk_cursor = buffer_start + 12;  // 跳过 "RIFF....WAVE" 头
    while (chunk_cursor + 8 <= buffer_end) {
        char chunk_id[5] = {0};
        std::memcpy(chunk_id, chunk_cursor, 4);
        const uint32_t chunk_size = read_u32_le(chunk_cursor + 4);
        const uint8_t* chunk_body = chunk_cursor + 8;
        if (chunk_body + chunk_size > buffer_end) {
            break;  // 容忍被截断的最后一个块
        }
        if (std::memcmp(chunk_id, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = read_u16_le(chunk_body);
            channel_count = read_u16_le(chunk_body + 2);
            sample_rate = read_u32_le(chunk_body + 4);
            bits_per_sample = read_u16_le(chunk_body + 14);
            if (audio_format == 0xFFFE && chunk_size >= 40) {
                // WAVE_FORMAT_EXTENSIBLE：真实格式存在子格式 GUID 的前 2 字节
                audio_format = read_u16_le(chunk_body + 24);
            }
            fmt_chunk_found = true;
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            data_chunk = chunk_body;
            data_chunk_size = chunk_size;
        }
        // 每个 chunk 按 2 字节对齐（奇数长度会有 1 字节填充）
        chunk_cursor = chunk_body + chunk_size + (chunk_size & 1);
    }

    if (!fmt_chunk_found || data_chunk == nullptr || data_chunk_size == 0) {
        err = "missing fmt/data chunk";
        return false;
    }

    const bool is_integer_pcm = audio_format == 1;
    const bool is_float_pcm = audio_format == 3;
    if (!is_integer_pcm && !is_float_pcm) {
        err = "unsupported WAV format (need PCM or IEEE float)";
        return false;
    }
    if (channel_count == 0) {
        err = "invalid channel count";
        return false;
    }

    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0 || bits_per_sample % 8 != 0) {
        err = "unsupported bit depth";
        return false;
    }
    const size_t total_samples_available = data_chunk_size / bytes_per_sample;
    const size_t frame_count = total_samples_available / channel_count;
    out.samples.resize(frame_count, 0.0f);
    out.sample_rate = static_cast<int>(sample_rate);
    out.channels = channel_count;
    out.bits_per_sample = bits_per_sample;

    // 逐帧解码：所有声道求和取平均，得到单声道 [-1, 1] 浮点
    for (size_t frame_index = 0; frame_index < frame_count; ++frame_index) {
        double channel_sum = 0.0;
        for (int channel_index = 0; channel_index < channel_count; ++channel_index) {
            const uint8_t* sample_ptr =
                data_chunk + (frame_index * channel_count + channel_index) * bytes_per_sample;
            double sample_value = 0.0;
            if (is_integer_pcm) {
                if (bits_per_sample == 8) {
                    // 8 位 WAV 是无符号存储，128 为静音中点
                    sample_value = (static_cast<int>(sample_ptr[0]) - 128) / 128.0;
                } else if (bits_per_sample == 16) {
                    const int16_t int_value = static_cast<int16_t>(read_u16_le(sample_ptr));
                    sample_value = int_value / 32768.0;
                } else if (bits_per_sample == 24) {
                    const int32_t low_bits = static_cast<int32_t>(sample_ptr[0]) |
                                             (static_cast<int32_t>(sample_ptr[1]) << 8) |
                                             (static_cast<int32_t>(sample_ptr[2]) << 16);
                    // 24 位符号扩展到 32 位
                    const int32_t signed_value =
                        (low_bits & 0x800000) ? (low_bits | 0xFF000000) : low_bits;
                    sample_value = signed_value / 8388608.0;
                } else if (bits_per_sample == 32) {
                    const int32_t signed_value = static_cast<int32_t>(read_u32_le(sample_ptr));
                    sample_value = signed_value / 2147483648.0;
                }
            } else {  // IEEE float32
                float float_value;
                const uint32_t raw_bits = read_u32_le(sample_ptr);
                std::memcpy(&float_value, &raw_bits, 4);
                sample_value = float_value;
            }
            channel_sum += sample_value;
        }
        out.samples[frame_index] = static_cast<float>(channel_sum / channel_count);
    }
    if (out.sample_rate <= 0) {
        err = "invalid sample rate";
        return false;
    }
    err.clear();
    return true;
}

}  // namespace

bool load_wav_file(const char* path, WavData& out, std::string& err) {
    FILE* file = std::fopen(path, "rb");
    if (!file) {
        err = "cannot open file: " + std::string(path);
        return false;
    }
    std::fseek(file, 0, SEEK_END);
    const long file_size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    if (file_size < 12) {
        std::fclose(file);
        err = "file too small to be a WAV";
        return false;
    }
    std::vector<uint8_t> file_buffer(static_cast<size_t>(file_size));
    const size_t bytes_read = std::fread(file_buffer.data(), 1, file_buffer.size(), file);
    std::fclose(file);
    if (bytes_read != file_buffer.size()) {
        err = "read failed";
        return false;
    }
    return parse_wav_buffer(file_buffer.data(), file_buffer.size(), out, err);
}

bool load_wav_memory(const uint8_t* data, size_t byte_count, WavData& out, std::string& err) {
    if (data == nullptr || byte_count < 12) {
        err = "buffer too small to be a WAV";
        return false;
    }
    return parse_wav_buffer(data, byte_count, out, err);
}

}  // namespace zhimiao
