// zhimiao/core/tests/test_pipeline.cpp
//
// 端到端回归测试：用 Meow 原版模型权重 + 3 个 CatMeows 官方样本，
// 验证 C++ 核心的完整管线（WAV 解码 -> 重采样 -> DSP 特征 -> 双分支推理 -> 融合）。
// 通过标准：
//   1. F_MIN01 (Food)   样本 -> top-1 = F 讨食
//   2. B_BRA01 (Brushing) 样本 -> top-1 = B 撒娇
//   3. I_MIN01 (Isolation) 样本 -> top-1 = I 孤独
//   4. 概率归一（三者和为 1）、波形条 24 个、结果确定性（两次分析一致）
//
// 用法: zhimiao_tests <assets目录>   （默认 "assets"，即仓库根目录运行）
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "zhimiao/api.h"
#include "zhimiao/dsp.h"
#include "zhimiao/wav.h"

namespace {

int passed_checks = 0;
int failed_checks = 0;

void check_condition(bool condition, const char* test_name) {
    if (condition) {
        ++passed_checks;
        std::printf("  [PASS] %s\n", test_name);
    } else {
        ++failed_checks;
        std::printf("  [FAIL] %s\n", test_name);
    }
}

// 加载模型 + 单个样本并分析，失败返回 false。
// wav_filename 是相对 assets 目录的路径（如 "samples/xxx.wav" 或 "samples_heldout/xxx.wav"）
bool analyze_sample(ZmEngine* engine, const std::string& assets_dir,
                    const char* wav_relative_path, ZmAnalysisResult& result_out) {
    const std::string wav_path = assets_dir + "/" + wav_relative_path;
    zhimiao::WavData wav_data;
    std::string error;
    if (!zhimiao::load_wav_file(wav_path.c_str(), wav_data, error)) {
        std::printf("  [ERROR] 无法解码 %s: %s\n", wav_path.c_str(), error.c_str());
        return false;
    }
    // 任意采样率 -> 8 kHz（官方样本本身就是 8 kHz，此处是恒等变换但保持通用）
    const std::vector<float> pcm_8k = zhimiao::dsp::resample_linear(
        wav_data.samples, wav_data.sample_rate, zhimiao::dsp::TARGET_SR);
    const int status =
        zm_analyze_pcm_8k(engine, pcm_8k.data(), static_cast<int32_t>(pcm_8k.size()),
                          &result_out);
    if (status != ZM_OK) {
        std::printf("  [ERROR] 分析失败 (%s): 错误码 %d\n", wav_path.c_str(), status);
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string assets_dir = (argc >= 2) ? argv[1] : "assets";

    std::printf("== zhimiao 核心管线回归测试 ==\n");

    // ---- 0. 模型加载 ----
    std::printf("[0] 模型加载\n");
    const std::string model_path = assets_dir + "/models/cat_ai_model.json";
    FILE* model_file = std::fopen(model_path.c_str(), "rb");
    check_condition(model_file != nullptr, "模型文件存在");
    if (model_file == nullptr) return 1;
    std::fseek(model_file, 0, SEEK_END);
    const long model_size = std::ftell(model_file);
    std::fseek(model_file, 0, SEEK_SET);
    std::string model_text(static_cast<size_t>(model_size), '\0');
    const size_t bytes_read = std::fread(&model_text[0], 1, model_text.size(), model_file);
    std::fclose(model_file);
    check_condition(bytes_read == model_text.size(), "模型文件完整读取");

    const char* model_error = nullptr;
    ZmEngine* engine = zm_engine_create_from_json(model_text.data(), model_text.size(),
                                                  &model_error);
    check_condition(engine != nullptr, "引擎创建成功");
    if (engine == nullptr) {
        std::printf("  模型错误: %s\n", model_error ? model_error : "?");
        return 1;
    }

    // ---- 1. 三样本 top-1 分类 ----
    std::printf("[1] 官方样本分类（期望 top-1 与 CatMeows 场景标注一致）\n");
    ZmAnalysisResult food_result;
    ZmAnalysisResult brushing_result;
    ZmAnalysisResult isolation_result;
    const bool food_ok =
        analyze_sample(engine, assets_dir, "samples/F_MIN01_EU_FN_BEN01_102.wav", food_result);
    const bool brushing_ok =
        analyze_sample(engine, assets_dir, "samples/B_BRA01_MC_MN_SIM01_301.wav", brushing_result);
    const bool isolation_ok =
        analyze_sample(engine, assets_dir, "samples/I_MIN01_EU_FN_BEN01_106.wav", isolation_result);
    check_condition(food_ok, "Food 样本分析成功");
    check_condition(brushing_ok, "Brushing 样本分析成功");
    check_condition(isolation_ok, "Isolation 样本分析成功");

    if (food_ok && brushing_ok && isolation_ok) {
        // 重训模型（训练/运行时特征同源，见 train/）后三个内置样本应全部 top-1 正确。
        // 注意：内置样本属于训练数据分布（CatMeows），高置信度是预期行为；
        // 真实泛化能力见下方 held-out 断言与 README 的诚实指标。
        check_condition(food_result.top_class == 1, "内置 Food 样本 -> 讨食(F)");
        check_condition(brushing_result.top_class == 0, "内置 Brushing 样本 -> 撒娇(B)");
        check_condition(isolation_result.top_class == 2, "内置 Isolation 样本 -> 孤独(I)");
        std::printf("    F: [%.3f %.3f %.3f]  B: [%.3f %.3f %.3f]  I: [%.3f %.3f %.3f]\n",
                    food_result.probs[0], food_result.probs[1], food_result.probs[2],
                    brushing_result.probs[0], brushing_result.probs[1], brushing_result.probs[2],
                    isolation_result.probs[0], isolation_result.probs[1], isolation_result.probs[2]);
    } else {
        check_condition(false, "三内置样本分析成功（前置条件）");
    }

    // ---- 1b. held-out 样本（模型训练时从未见过这两只猫）----
    std::printf("[1b] held-out 样本（跨猫泛化）\n");
    ZmAnalysisResult heldout_b, heldout_f, heldout_i;
    const bool heldout_b_ok =
        analyze_sample(engine, assets_dir, "samples_heldout/B_BAC01_MC_MN_SIM01_202.wav",
                       heldout_b);
    const bool heldout_f_ok =
        analyze_sample(engine, assets_dir, "samples_heldout/F_CAN01_EU_FN_GIA01_201.wav",
                       heldout_f);
    const bool heldout_i_ok =
        analyze_sample(engine, assets_dir, "samples_heldout/I_BLE01_EU_FN_DEL01_101.wav",
                       heldout_i);
    check_condition(heldout_b_ok && heldout_b.top_class == 0,
                    "held-out B 样本 -> 撒娇(B)");
    check_condition(heldout_f_ok && heldout_f.top_class == 1,
                    "held-out F 样本 -> 讨食(F)");
    check_condition(heldout_i_ok && heldout_i.top_class == 2,
                    "held-out I 样本 -> 孤独(I)");
    std::printf("    held-out 概率: B=[%.3f %.3f %.3f] F=[%.3f %.3f %.3f] I=[%.3f %.3f %.3f]\n",
                heldout_b.probs[0], heldout_b.probs[1], heldout_b.probs[2],
                heldout_f.probs[0], heldout_f.probs[1], heldout_f.probs[2],
                heldout_i.probs[0], heldout_i.probs[1], heldout_i.probs[2]);

    // ---- 1c. WAV 内存字节接口（鸿蒙 rawfile / 文件选择器的路径）----
    std::printf("[1c] WAV 内存字节接口与文件路径结果一致性\n");
    {
        const std::string wav_path = assets_dir + "/samples/I_MIN01_EU_FN_BEN01_106.wav";
        FILE* wav_file = std::fopen(wav_path.c_str(), "rb");
        check_condition(wav_file != nullptr, "读取样本文件供内存接口测试");
        if (wav_file != nullptr) {
            std::fseek(wav_file, 0, SEEK_END);
            const long wav_size = std::ftell(wav_file);
            std::fseek(wav_file, 0, SEEK_SET);
            std::vector<uint8_t> wav_bytes(static_cast<size_t>(wav_size));
            const size_t bytes_read =
                std::fread(wav_bytes.data(), 1, wav_bytes.size(), wav_file);
            std::fclose(wav_file);
            check_condition(bytes_read == wav_bytes.size(), "样本字节完整读取");
            ZmAnalysisResult memory_result;
            const int memory_status = zm_analyze_wav_bytes(engine, wav_bytes.data(),
                                                           static_cast<int32_t>(wav_bytes.size()),
                                                           &memory_result);
            check_condition(memory_status == ZM_OK, "zm_analyze_wav_bytes 返回成功");
            if (memory_status == ZM_OK && isolation_ok) {
                // 内存入口与文件入口应给出一致结论（重采样为恒等变换时逐位一致）
                const double probability_gap =
                    std::fabs(memory_result.probs[2] - isolation_result.probs[2]);
                check_condition(memory_result.top_class == 2 && probability_gap < 1e-6,
                                "内存接口与文件接口结果一致");
            }
            ZmAnalysisResult short_buffer_result;
            check_condition(zm_analyze_wav_bytes(engine, wav_bytes.data(), 8,
                                                 &short_buffer_result) < 0,
                            "过短字节缓冲返回错误码");
        }
    }

    // ---- 2. 数值健全性 ----
    std::printf("[2] 数值健全性\n");
    if (food_ok) {
        const double probability_sum =
            food_result.probs[0] + food_result.probs[1] + food_result.probs[2];
        check_condition(std::fabs(probability_sum - 1.0) < 1e-6, "概率和为 1");
        check_condition(food_result.confidence >= 0.0 && food_result.confidence <= 1.0,
                        "置信度在 [0,1]");
        check_condition(food_result.pitch_hz >= 160.0 && food_result.pitch_hz <= 1950.0,
                        "基频落在猫叫区间 160~1950 Hz");
        bool bars_valid = true;
        for (int bar_index = 0; bar_index < 24; ++bar_index) {
            const float bar_value = food_result.waveform_bars[bar_index];
            if (!(bar_value >= 0.12f && bar_value <= 1.0f)) bars_valid = false;
        }
        check_condition(bars_valid, "24 个波形条都在 [0.12, 1.0]");
    }

    // ---- 3. 确定性 ----
    std::printf("[3] 确定性（同一输入两次分析结果一致）\n");
    if (food_ok) {
        ZmAnalysisResult repeat_result;
        const bool repeat_ok =
            analyze_sample(engine, assets_dir, "samples/F_MIN01_EU_FN_BEN01_102.wav",
                           repeat_result);
        bool identical = repeat_ok;
        if (repeat_ok) {
            for (int class_index = 0; class_index < 3; ++class_index) {
                if (std::fabs(repeat_result.probs[class_index] - food_result.probs[class_index]) >
                    1e-12) {
                    identical = false;
                }
            }
        }
        check_condition(identical, "两次分析概率完全一致");
    }

    // ---- 4. 错误处理 ----
    std::printf("[4] 错误处理\n");
    check_condition(zm_analyze_pcm(nullptr, nullptr, 100, 1, 8000, nullptr) ==
                        ZM_ERR_NULL_ARGUMENT,
                    "空指针参数返回错误码");
    ZmAnalysisResult dummy_result;
    check_condition(zm_analyze_pcm(engine, nullptr, 0, 1, 8000, &dummy_result) < 0,
                    "空音频返回错误码");
    check_condition(zm_engine_create_from_json("not json", 8, &model_error) == nullptr,
                    "坏模型 JSON 返回 nullptr");

    zm_engine_destroy(engine);
    std::printf("\n== 结果: %d 通过, %d 失败 ==\n", passed_checks, failed_checks);
    return failed_checks == 0 ? 0 : 1;
}
