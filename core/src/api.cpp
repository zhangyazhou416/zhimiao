// zhimiao/core/src/api.cpp
//
// C ABI 的实现：把不透明句柄转换回 C++ 对象，委托给 ZmEngine，
// 并负责多声道混音与重采样。全部入口都不抛异常（只返回错误码）。
#include "zhimiao/api.h"

#include <new>
#include <string>
#include <vector>

#include "zhimiao/dsp.h"
#include "zhimiao/engine.h"
#include "zhimiao/wav.h"

namespace {

const char* const kClassLabelsEn[3] = {"brushing", "food", "isolation"};
const char* const kClassLabelsZh[3] = {"撒娇抚摸", "讨食", "孤独不安"};

// 把 C++ 异常隔离在 ABI 边界内：任何 std::bad_alloc 等都转为错误码
template <typename Func>
int run_guarded(Func&& body) {
    try {
        return body();
    } catch (...) {
        return ZM_ERR_BAD_MODEL;
    }
}

// C++ 分析结果 -> C POD 结果（三个分析入口共用，避免重复打包代码）
void pack_result(const zhimiao::ZmAnalysis& analysis, ZmAnalysisResult* result_out) {
    result_out->probs[0] = analysis.probs[0];
    result_out->probs[1] = analysis.probs[1];
    result_out->probs[2] = analysis.probs[2];
    result_out->top_class = analysis.top_class;
    result_out->confidence = analysis.confidence;
    result_out->pitch_hz = analysis.pitch_hz;
    result_out->raw_duration_sec = analysis.raw_duration_sec;
    result_out->clean_duration_sec = analysis.clean_duration_sec;
    result_out->rms_energy = analysis.rms_energy;
    result_out->peak_pos = analysis.peak_pos;
    for (int bar_index = 0; bar_index < 24; ++bar_index) {
        result_out->waveform_bars[bar_index] = analysis.waveform_bars[bar_index];
    }
}

}  // namespace

ZmEngine* zm_engine_create_from_json(const char* json_text, size_t json_length,
                                     const char** error_message) {
    if (error_message) *error_message = nullptr;
    if (json_text == nullptr || json_length == 0) {
        if (error_message) *error_message = "json_text is null or empty";
        return nullptr;
    }
    try {
        zhimiao::ZmEngine* engine = new zhimiao::ZmEngine();
        std::string load_error;
        if (!engine->load_from_json_text(std::string(json_text, json_length), load_error)) {
            delete engine;
            // load_error 是局部变量，调用方拿到的指针必须指向更长寿命的存储：
            // 用 thread_local 缓冲保证返回的 const char* 在调用方使用期间有效
            static thread_local std::string error_storage;
            error_storage = load_error;
            if (error_message) *error_message = error_storage.c_str();
            return nullptr;
        }
        return engine;
    } catch (...) {
        if (error_message) *error_message = "out of memory";
        return nullptr;
    }
}

void zm_engine_destroy(ZmEngine* engine) {
    delete engine;  // delete nullptr 是安全的
}

int zm_analyze_pcm(ZmEngine* engine, const int16_t* interleaved_pcm, int32_t sample_count,
                   int32_t channel_count, int32_t sample_rate, ZmAnalysisResult* result_out) {
    if (engine == nullptr || interleaved_pcm == nullptr || result_out == nullptr) {
        return ZM_ERR_NULL_ARGUMENT;
    }
    if (sample_count <= 0 || channel_count < 1 || sample_rate <= 0) {
        return ZM_ERR_BAD_SAMPLE_RATE;
    }
    return run_guarded([&]() -> int {
        // 第 1 步：多声道交错 PCM -> 单声道 float（求和取平均，归一化 /32768）
        const size_t frame_count = static_cast<size_t>(sample_count) / channel_count;
        std::vector<float> mono_samples(frame_count);
        for (size_t frame_index = 0; frame_index < frame_count; ++frame_index) {
            double channel_sum = 0.0;
            for (int channel_index = 0; channel_index < channel_count; ++channel_index) {
                channel_sum += static_cast<double>(
                    interleaved_pcm[frame_index * channel_count + channel_index]);
            }
            mono_samples[frame_index] =
                static_cast<float>(channel_sum / channel_count / 32768.0);
        }
        // 第 2 步：线性重采样到 8 kHz（已是 8 kHz 则原样返回）
        std::vector<float> pcm_8k =
            zhimiao::dsp::resample_linear(mono_samples, sample_rate, zhimiao::dsp::TARGET_SR);
        // 第 3 步：完整分析
        zhimiao::ZmAnalysis analysis;
        std::string engine_error;
        if (!engine->analyze(pcm_8k.data(), pcm_8k.size(), true, &analysis, engine_error)) {
            return ZM_ERR_EMPTY_AUDIO;
        }
        pack_result(analysis, result_out);
        return ZM_OK;
    });
}

int zm_analyze_pcm_8k(ZmEngine* engine, const float* mono_pcm_8k, int32_t sample_count,
                      ZmAnalysisResult* result_out) {
    if (engine == nullptr || mono_pcm_8k == nullptr || result_out == nullptr) {
        return ZM_ERR_NULL_ARGUMENT;
    }
    if (sample_count <= 0) return ZM_ERR_EMPTY_AUDIO;
    return run_guarded([&]() -> int {
        zhimiao::ZmAnalysis analysis;
        std::string engine_error;
        if (!engine->analyze(mono_pcm_8k, static_cast<size_t>(sample_count), true, &analysis,
                             engine_error)) {
            return ZM_ERR_EMPTY_AUDIO;
        }
        pack_result(analysis, result_out);
        return ZM_OK;
    });
}

int zm_analyze_wav_bytes(ZmEngine* engine, const uint8_t* wav_bytes, int32_t byte_count,
                         ZmAnalysisResult* result_out) {
    if (engine == nullptr || wav_bytes == nullptr || result_out == nullptr) {
        return ZM_ERR_NULL_ARGUMENT;
    }
    if (byte_count < 12) return ZM_ERR_EMPTY_AUDIO;
    return run_guarded([&]() -> int {
        // 解码 WAV 内存字节（rawfile / 文件选择器场景）
        zhimiao::WavData wav_data;
        std::string decode_error;
        if (!zhimiao::load_wav_memory(wav_bytes, static_cast<size_t>(byte_count), wav_data,
                                      decode_error)) {
            return ZM_ERR_EMPTY_AUDIO;
        }
        // 任意采样率重采样到 8 kHz（样本为 8 kHz 时是恒等变换）
        std::vector<float> pcm_8k = zhimiao::dsp::resample_linear(
            wav_data.samples, wav_data.sample_rate, zhimiao::dsp::TARGET_SR);
        zhimiao::ZmAnalysis analysis;
        std::string engine_error;
        if (!engine->analyze(pcm_8k.data(), pcm_8k.size(), true, &analysis, engine_error)) {
            return ZM_ERR_EMPTY_AUDIO;
        }
        pack_result(analysis, result_out);
        return ZM_OK;
    });
}

const char* zm_class_label(int32_t class_index) {
    if (class_index < 0 || class_index >= 3) return "unknown";
    return kClassLabelsEn[class_index];
}

const char* zm_class_label_zh(int32_t class_index) {
    if (class_index < 0 || class_index >= 3) return "未知";
    return kClassLabelsZh[class_index];
}

int zm_version(void) { return 0 * 10000 + 1 * 100 + 0; /* v0.1.0 */ }
