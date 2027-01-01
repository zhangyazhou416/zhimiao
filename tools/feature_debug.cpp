// zhimiao/tools/feature_debug.cpp
//
// 移植验证调试工具（不进正式发布）：
//   1. FFT/Mel 自检：1 kHz 正弦波应产生正常归一化的 Mel 谱
//   2. 特征分布体检：把 C++ 提取的 234 维特征按模型自带 scaler 归一化，
//      统计 |z| 超标特征——z 值异常大说明特征提取与训练分布不一致
//   3. 融合结果输出
//
// 用法: feature_debug <模型.json> <样本.wav> [...]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "zhimiao/api.h"
#include "zhimiao/dsp.h"
#include "zhimiao/json.h"
#include "zhimiao/wav.h"

namespace {

bool read_file_text(const char* path, std::string& out_text) {
    FILE* file = std::fopen(path, "rb");
    if (file == nullptr) return false;
    std::fseek(file, 0, SEEK_END);
    const long file_size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    out_text.resize(static_cast<size_t>(file_size));
    const size_t bytes_read = std::fread(&out_text[0], 1, out_text.size(), file);
    std::fclose(file);
    return bytes_read == out_text.size();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "用法: %s [--json-features] <模型.json> <样本.wav> [...]\n", argv[0]);
        return 1;
    }
    // --json-features: 每个样本输出一行 JSON（234 维特征全量 + 融合概率），
    // 供与 Python 参考实现（tools/reference/kt_reference.py）做数值对比
    bool dump_features_json = false;
    int first_argument = 1;
    if (std::string(argv[1]) == "--json-features") {
        dump_features_json = true;
        first_argument = 2;
    }
    if (argc <= first_argument + 1) {
        std::fprintf(stderr, "缺少模型或样本参数\n");
        return 1;
    }

    // ---------------- 1. FFT/Mel 自检（json 模式跳过） ----------------
    if (!dump_features_json) {
        std::printf("[FFT/Mel 自检]\n");
        // 生成 1 秒 1 kHz 正弦（幅度 0.5）
        std::vector<float> sine_signal(zhimiao::dsp::TARGET_SAMPLES);
        for (int sample_index = 0; sample_index < zhimiao::dsp::TARGET_SAMPLES; ++sample_index) {
            sine_signal[sample_index] = static_cast<float>(
                0.5 * std::sin(2.0 * M_PI * 1000.0 * sample_index / 8000.0));
        }
        const std::vector<float> mel_output =
            zhimiao::dsp::compute_mel_spectrogram_128x32(sine_signal.data(), sine_signal.size());
        double max_value = 0.0;
        int nonzero_count = 0;
        for (float v : mel_output) {
            max_value = std::max(max_value, static_cast<double>(v));
            if (v > 0.02f) ++nonzero_count;
        }
        std::printf("  Mel 谱 max = %.4f (期望 1.0), 非零比例 %.2f\n", max_value,
                    static_cast<double>(nonzero_count) / mel_output.size());
    }

    // ---------------- 2. 模型加载（模型路径 = first_argument 位置的参数） ----------------
    std::string model_text;
    if (!read_file_text(argv[first_argument], model_text)) {
        std::fprintf(stderr, "模型读取失败\n");
        return 1;
    }
    const char* model_error = nullptr;
    ZmEngine* engine = zm_engine_create_from_json(model_text.data(), model_text.size(),
                                                  &model_error);
    if (engine == nullptr) {
        std::fprintf(stderr, "模型加载失败: %s\n", model_error ? model_error : "?");
        return 1;
    }

    // 解析模型 JSON 里的 feature_names / scaler_mean / scaler_scale（供 z 体检）
    zhimiao::JsonValue model_root;
    std::string parse_error;
    if (!zhimiao::parse_json(model_text, model_root, parse_error)) {
        std::fprintf(stderr, "模型 JSON 解析失败: %s\n", parse_error.c_str());
        return 1;
    }
    std::vector<std::string> feature_names;
    std::vector<double> scaler_mean, scaler_scale;
    for (const auto& entry : model_root.find("feature_names")->arr) {
        feature_names.push_back(entry.str);
    }
    for (const auto& element : model_root.find("scaler_mean")->arr) {
        scaler_mean.push_back(element.as_double());
    }
    for (const auto& element : model_root.find("scaler_scale")->arr) {
        scaler_scale.push_back(element.as_double());
    }
    std::printf("模型字段: %zu 特征, scaler 就绪\n", feature_names.size());

    // ---------------- 3. 逐样本体检 ----------------
    for (int wav_argument = first_argument + 1; wav_argument < argc; ++wav_argument) {
        const char* wav_path = argv[wav_argument];
        zhimiao::WavData wav_data;
        std::string wav_error;
        if (!zhimiao::load_wav_file(wav_path, wav_data, wav_error)) {
            std::fprintf(stderr, "WAV 解码失败: %s\n", wav_error.c_str());
            continue;
        }

        // 234 维特征 + 融合结果
        const std::vector<float> pcm_8k = zhimiao::dsp::resample_linear(
            wav_data.samples, wav_data.sample_rate, zhimiao::dsp::TARGET_SR);
        const std::unordered_map<std::string, double> feature_map =
            zhimiao::dsp::extract234_features(pcm_8k.data(), pcm_8k.size());
        ZmAnalysisResult result;
        const int status = zm_analyze_pcm_8k(engine, pcm_8k.data(),
                                             static_cast<int32_t>(pcm_8k.size()), &result);

        if (dump_features_json) {
            // 全量特征 JSON（%.17g 保证 double 无损往返），供 Python 参考实现对比
            std::string json_line = "{\"file\":\"";
            json_line += wav_path;
            json_line += "\",\"features\":{";
            bool first_feature = true;
            for (const std::string& feature_name : feature_names) {
                const auto found = feature_map.find(feature_name);
                const double raw_value = (found != feature_map.end()) ? found->second : 0.0;
                if (!first_feature) json_line += ",";
                first_feature = false;
                char number_buffer[64];
                std::snprintf(number_buffer, sizeof(number_buffer), "\"%s\":%.17g",
                              feature_name.c_str(), raw_value);
                json_line += number_buffer;
            }
            char probs_buffer[160];
            std::snprintf(probs_buffer, sizeof(probs_buffer),
                          "},\"fused_probs\":[%.17g,%.17g,%.17g]}\n", result.probs[0],
                          result.probs[1], result.probs[2]);
            json_line += probs_buffer;
            std::printf("%s", json_line.c_str());
            continue;
        }

        std::printf("\n===== %s (%d Hz, %zu 样本) =====\n", wav_path, wav_data.sample_rate,
                    wav_data.samples.size());
        float peak_amplitude = 0.0f;
        for (float v : wav_data.samples) peak_amplitude = std::max(peak_amplitude, std::fabs(v));
        std::printf("  峰值幅度: %.4f\n", peak_amplitude);

        // z-score 体检：|z| 超标的特征说明提取值偏离训练分布
        struct ZEntry {
            std::string name;
            double z;
            double raw;
        };
        std::vector<ZEntry> z_entries;
        int within_3sigma = 0;
        for (size_t feature_index = 0; feature_index < feature_names.size(); ++feature_index) {
            const auto found = feature_map.find(feature_names[feature_index]);
            const double raw_value = (found != feature_map.end()) ? found->second : 0.0;
            const double scale_factor =
                scaler_scale[feature_index] > 1e-12 ? scaler_scale[feature_index] : 1.0;
            const double z_value = (raw_value - scaler_mean[feature_index]) / scale_factor;
            if (std::fabs(z_value) <= 3.0) ++within_3sigma;
            z_entries.push_back({feature_names[feature_index], z_value, raw_value});
        }
        std::sort(z_entries.begin(), z_entries.end(), [](const ZEntry& a, const ZEntry& b) {
            return std::fabs(a.z) > std::fabs(b.z);
        });
        std::printf("  |z|<=3 的特征: %d / %zu\n", within_3sigma, feature_names.size());
        std::printf("  |z| 最大的 12 个特征:\n");
        for (int rank = 0; rank < 12 && rank < static_cast<int>(z_entries.size()); ++rank) {
            std::printf("    %-24s raw=%12.5g  z=%9.3f\n", z_entries[rank].name.c_str(),
                        z_entries[rank].raw, z_entries[rank].z);
        }

        std::printf("  融合: B=%.4f F=%.4f I=%.4f  top=%s\n", result.probs[0], result.probs[1],
                    result.probs[2], zm_class_label(result.top_class));
        std::printf("  基频 %.1f Hz, 裁剪 %.2fs\n", result.pitch_hz,
                    result.clean_duration_sec);
    }

    zm_engine_destroy(engine);
    return 0;
}
