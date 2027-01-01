// zhimiao/tools/zhimiao_cli.cpp
//
// 命令行验证工具：加载模型 + 分析 wav 文件，打印 B/F/I 三类概率。
// 用途：桌面端快速验证 C++ 核心与 Meow 原版权重的一致性。
//
// 用法：
//   zhimiao_cli <模型.json> <样本1.wav> [样本2.wav ...]
//   zhimiao_cli --json <模型.json> <样本1.wav> ...   额外输出单行 JSON
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "zhimiao/api.h"
#include "zhimiao/dsp.h"
#include "zhimiao/wav.h"

namespace {

// 读整个文件到内存（供 zm_engine_create_from_json 使用）
bool read_file_text(const char* path, std::string& out_text, std::string& out_error) {
    FILE* file = std::fopen(path, "rb");
    if (file == nullptr) {
        out_error = std::string("cannot open ") + path;
        return false;
    }
    std::fseek(file, 0, SEEK_END);
    const long file_size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    out_text.resize(static_cast<size_t>(file_size));
    const size_t bytes_read = std::fread(&out_text[0], 1, out_text.size(), file);
    std::fclose(file);
    if (bytes_read != out_text.size()) {
        out_error = std::string("short read on ") + path;
        return false;
    }
    return true;
}

// 打印一段录音的完整分析结果
void print_analysis(const char* wav_path, const ZmAnalysisResult& result) {
    const char* label_en = zm_class_label(result.top_class);
    const char* label_zh = zm_class_label_zh(result.top_class);
    std::printf("%s\n", wav_path);
    std::printf("  意图: %s (%s)  置信度 %.1f%%\n", label_zh, label_en,
                result.confidence * 100.0);
    std::printf("  概率: B撒娇 %.3f | F讨食 %.3f | I孤独 %.3f\n", result.probs[0],
                result.probs[1], result.probs[2]);
    std::printf("  基频 %.1f Hz | 原始 %.2fs -> 裁剪 %.2fs | RMS %.4f | 峰位 %.2f\n",
                result.pitch_hz, result.raw_duration_sec, result.clean_duration_sec,
                result.rms_energy, result.peak_pos);
    std::printf("  单行JSON: {\"label\":\"%s\",\"confidence\":%.4f,\"probs\":[%.4f,%.4f,%.4f],"
                "\"pitch_hz\":%.1f}\n\n",
                label_en, result.confidence, result.probs[0], result.probs[1],
                result.probs[2], result.pitch_hz);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "用法: %s [--json] <模型.json> <样本1.wav> [样本2.wav ...]\n",
                     argv[0]);
        return 1;
    }
    int argument_offset = 1;
    bool want_json = false;
    if (std::strcmp(argv[argument_offset], "--json") == 0) {
        want_json = true;
        ++argument_offset;
    }

    // 加载模型
    std::string model_text;
    std::string file_error;
    if (!read_file_text(argv[argument_offset], model_text, file_error)) {
        std::fprintf(stderr, "读取模型失败: %s\n", file_error.c_str());
        return 1;
    }
    const char* model_error = nullptr;
    ZmEngine* engine = zm_engine_create_from_json(model_text.data(), model_text.size(),
                                                  &model_error);
    if (engine == nullptr) {
        std::fprintf(stderr, "模型加载失败: %s\n", model_error ? model_error : "unknown");
        return 1;
    }
    std::printf("模型加载成功 (核心库 v%d.%d.%d)\n\n", zm_version() / 10000,
                (zm_version() / 100) % 100, zm_version() % 100);

    // 逐个分析 wav
    int failure_count = 0;
    for (int wav_argument = argument_offset + 1; wav_argument < argc; ++wav_argument) {
        const char* wav_path = argv[wav_argument];
        zhimiao::WavData wav_data;
        std::string wav_error;
        if (!zhimiao::load_wav_file(wav_path, wav_data, wav_error)) {
            std::fprintf(stderr, "WAV 解码失败 (%s): %s\n", wav_path, wav_error.c_str());
            ++failure_count;
            continue;
        }
        // 任意采样率先统一重采样到 8 kHz（样本恰好 8 kHz 时是恒等变换），
        // 再走 8k float 专用接口
        const std::vector<float> pcm_8k = zhimiao::dsp::resample_linear(
            wav_data.samples, wav_data.sample_rate, zhimiao::dsp::TARGET_SR);
        ZmAnalysisResult result;
        const int status = zm_analyze_pcm_8k(engine, pcm_8k.data(),
                                             static_cast<int32_t>(pcm_8k.size()), &result);
        if (status != ZM_OK) {
            std::fprintf(stderr, "分析失败 (%s): 错误码 %d\n", wav_path, status);
            ++failure_count;
            continue;
        }
        if (want_json) {
            std::printf("{\"file\":\"%s\",\"label\":\"%s\",\"confidence\":%.4f,"
                        "\"probs\":[%.4f,%.4f,%.4f],\"pitch_hz\":%.1f}\n",
                        wav_path, zm_class_label(result.top_class), result.confidence,
                        result.probs[0], result.probs[1], result.probs[2], result.pitch_hz);
        } else {
            print_analysis(wav_path, result);
        }
    }

    zm_engine_destroy(engine);
    return failure_count == 0 ? 0 : 1;
}
