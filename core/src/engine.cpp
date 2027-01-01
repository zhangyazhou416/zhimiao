// zhimiao/core/src/engine.cpp
//
// CatAiInferenceEngine.kt（MIT）的 1:1 C++ 移植。数值行为对齐说明：
//   - CNN 分支：权重存 float，卷积/BN/池化按 float 累加（与 Kotlin FloatArray 一致）；
//     全连接层按 double 累加（Kotlin 中 fc 的 sum 是 Double）；
//   - 声学分支：全程 double；
//   - 两分支的循环顺序也保持一致，保证浮点舍入路径相同。
#include "zhimiao/engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "zhimiao/dsp.h"
#include "zhimiao/json.h"

namespace zhimiao {
namespace {

// 数值稳定的 softmax（减去最大 logit 再取指数）
void softmax3(const double logits[3], double probabilities_out[3]) {
    const double max_logit = std::max({logits[0], logits[1], logits[2]});
    double exponent_sum = 0.0;
    for (int class_index = 0; class_index < 3; ++class_index) {
        probabilities_out[class_index] = std::exp(logits[class_index] - max_logit);
        exponent_sum += probabilities_out[class_index];
    }
    if (exponent_sum < 1e-12) exponent_sum = 1e-12;
    for (int class_index = 0; class_index < 3; ++class_index) {
        probabilities_out[class_index] /= exponent_sum;
    }
}

// 二维卷积层：kernel 3x3、padding 1（"same"输出尺寸），float 累加。
// 循环顺序（out_channel -> y -> x -> in_channel -> ky -> kx）与 Kotlin 完全一致，
// 这是保证与 Android 端逐位相同结果的关键。
std::vector<float> conv2d_3x3_pad1(const float* input_tensor, int in_channel_count,
                                   int input_height, int input_width, const float* kernel_weights,
                                   const float* bias_values, int out_channel_count) {
    const int plane_size = input_height * input_width;
    std::vector<float> output_tensor(static_cast<size_t>(out_channel_count) * plane_size);
    for (int out_channel = 0; out_channel < out_channel_count; ++out_channel) {
        const float channel_bias = bias_values[out_channel];
        const size_t output_offset = static_cast<size_t>(out_channel) * plane_size;
        // 当前输出通道对应的卷积核起始位置：每个核是 in_channel * 3 * 3 个数
        const size_t kernel_oc_offset =
            static_cast<size_t>(out_channel) * in_channel_count * 9;
        for (int output_y = 0; output_y < input_height; ++output_y) {
            for (int output_x = 0; output_x < input_width; ++output_x) {
                float accumulation = channel_bias;
                for (int in_channel = 0; in_channel < in_channel_count; ++in_channel) {
                    const size_t input_offset = static_cast<size_t>(in_channel) * plane_size;
                    const size_t kernel_offset =
                        kernel_oc_offset + static_cast<size_t>(in_channel) * 9;
                    for (int kernel_dy = -1; kernel_dy <= 1; ++kernel_dy) {
                        const int input_y = output_y + kernel_dy;
                        if (input_y < 0 || input_y >= input_height) continue;  // padding
                        const size_t input_row_base =
                            input_offset + static_cast<size_t>(input_y) * input_width;
                        const size_t kernel_row_base =
                            kernel_offset + static_cast<size_t>(kernel_dy + 1) * 3;
                        for (int kernel_dx = -1; kernel_dx <= 1; ++kernel_dx) {
                            const int input_x = output_x + kernel_dx;
                            if (input_x < 0 || input_x >= input_width) continue;  // padding
                            accumulation += input_tensor[input_row_base + input_x] *
                                            kernel_weights[kernel_row_base + (kernel_dx + 1)];
                        }
                    }
                }
                output_tensor[output_offset + static_cast<size_t>(output_y) * input_width +
                              output_x] = accumulation;
            }
        }
    }
    return output_tensor;
}

// BatchNorm + ReLU（逐通道仿射 + 截断负值），eps=1e-5 与 PyTorch/Kotlin 一致。
void batch_norm_relu_in_place(float* tensor, int channel_count, int plane_size,
                              const float* gamma_weights, const float* beta_weights,
                              const float* running_mean, const float* running_var) {
    const float epsilon = 1e-5f;
    for (int channel_index = 0; channel_index < channel_count; ++channel_index) {
        // 预先折叠成 scale/shift：y = x * scale + shift
        const float inv_std =
            1.0f / std::sqrt(running_var[channel_index] + epsilon);
        const float norm_scale = gamma_weights[channel_index] * inv_std;
        const float norm_shift =
            beta_weights[channel_index] - running_mean[channel_index] * norm_scale;
        const size_t channel_offset = static_cast<size_t>(channel_index) * plane_size;
        for (int element_index = 0; element_index < plane_size; ++element_index) {
            const float normalized_value =
                tensor[channel_offset + element_index] * norm_scale + norm_shift;
            tensor[channel_offset + element_index] =
                normalized_value > 0.0f ? normalized_value : 0.0f;  // ReLU
        }
    }
}

// 2x2 最大池化，步长 2（输出尺寸减半）
std::vector<float> max_pool_2x2(const std::vector<float>& input_tensor, int channel_count,
                                int input_height, int input_width) {
    const int output_height = input_height / 2;
    const int output_width = input_width / 2;
    std::vector<float> output_tensor(static_cast<size_t>(channel_count) * output_height *
                                     output_width);
    for (int channel_index = 0; channel_index < channel_count; ++channel_index) {
        const size_t input_base = static_cast<size_t>(channel_index) * input_height * input_width;
        const size_t output_base =
            static_cast<size_t>(channel_index) * output_height * output_width;
        for (int output_y = 0; output_y < output_height; ++output_y) {
            const int input_y = output_y * 2;
            for (int output_x = 0; output_x < output_width; ++output_x) {
                const int input_x = output_x * 2;
                // 池化窗口内的 4 个候选值取最大
                const float pool_candidate_00 = input_tensor[input_base + input_y * input_width + input_x];
                const float pool_candidate_01 = input_tensor[input_base + input_y * input_width + input_x + 1];
                const float pool_candidate_10 = input_tensor[input_base + (input_y + 1) * input_width + input_x];
                const float pool_candidate_11 = input_tensor[input_base + (input_y + 1) * input_width + input_x + 1];
                output_tensor[output_base + static_cast<size_t>(output_y) * output_width +
                              output_x] = std::max({pool_candidate_00, pool_candidate_01,
                                                    pool_candidate_10, pool_candidate_11});
            }
        }
    }
    return output_tensor;
}

}  // namespace

bool ZmEngine::load_from_json_text(const std::string& json_text, std::string& err) {
    JsonValue root;
    if (!parse_json(json_text, root, err)) return false;

    // 取出各权重字段指针（缺失时在后面统一报错）
    const JsonValue* feature_names = root.find("feature_names");
    const JsonValue* scaler_mean = root.find("scaler_mean");
    const JsonValue* scaler_scale = root.find("scaler_scale");
    const JsonValue* selected_indices = root.find("selected_indices");
    const JsonValue* logreg_coef = root.find("logreg_coef");
    const JsonValue* logreg_intercept = root.find("logreg_intercept");
    const JsonValue* cnn_weights = root.find("cnn");
    if (!feature_names || !scaler_mean || !scaler_scale || !selected_indices || !logreg_coef ||
        !logreg_intercept || !cnn_weights) {
        err = "model json missing required fields";
        return false;
    }

    // 各数组字段的读取 lambda：类型不符即失败
    auto read_double_array = [](const JsonValue* array, std::vector<double>& out) {
        out.clear();
        if (!array || array->type != JsonValue::Type::Array) return false;
        out.reserve(array->arr.size());
        for (const JsonValue& element : array->arr) out.push_back(element.as_double());
        return true;
    };
    auto read_int_array = [](const JsonValue* array, std::vector<int>& out) {
        out.clear();
        if (!array || array->type != JsonValue::Type::Array) return false;
        out.reserve(array->arr.size());
        for (const JsonValue& element : array->arr) out.push_back(element.as_int());
        return true;
    };
    auto read_string_array = [](const JsonValue* array, std::vector<std::string>& out) {
        out.clear();
        if (!array || array->type != JsonValue::Type::Array) return false;
        out.reserve(array->arr.size());
        for (const JsonValue& element : array->arr) {
            if (element.type != JsonValue::Type::String) return false;
            out.push_back(element.str);
        }
        return true;
    };
    auto read_float_array = [](const JsonValue* array, std::vector<float>& out) {
        out.clear();
        if (!array || array->type != JsonValue::Type::Array) return false;
        out.reserve(array->arr.size());
        for (const JsonValue& element : array->arr) {
            out.push_back(static_cast<float>(element.as_double()));
        }
        return true;
    };

    // 声学分支权重
    if (!read_string_array(feature_names, feature_names_) ||
        !read_double_array(scaler_mean, scaler_mean_) ||
        !read_double_array(scaler_scale, scaler_scale_) ||
        !read_int_array(selected_indices, selected_indices_) ||
        !read_double_array(logreg_coef, logreg_coef_) ||
        !read_double_array(logreg_intercept, logreg_intercept_)) {
        err = "model json malformed in acoustic branch";
        return false;
    }
    // CNN 分支权重
    if (!read_float_array(cnn_weights->find("conv1.weight"), conv1_weight_) ||
        !read_float_array(cnn_weights->find("conv1.bias"), conv1_bias_) ||
        !read_float_array(cnn_weights->find("bn1.weight"), bn1_weight_) ||
        !read_float_array(cnn_weights->find("bn1.bias"), bn1_bias_) ||
        !read_float_array(cnn_weights->find("bn1.running_mean"), bn1_running_mean_) ||
        !read_float_array(cnn_weights->find("bn1.running_var"), bn1_running_var_) ||
        !read_float_array(cnn_weights->find("conv2.weight"), conv2_weight_) ||
        !read_float_array(cnn_weights->find("conv2.bias"), conv2_bias_) ||
        !read_float_array(cnn_weights->find("bn2.weight"), bn2_weight_) ||
        !read_float_array(cnn_weights->find("bn2.bias"), bn2_bias_) ||
        !read_float_array(cnn_weights->find("bn2.running_mean"), bn2_running_mean_) ||
        !read_float_array(cnn_weights->find("bn2.running_var"), bn2_running_var_) ||
        !read_float_array(cnn_weights->find("fc.weight"), fc_weight_) ||
        !read_float_array(cnn_weights->find("fc.bias"), fc_bias_)) {
        err = "model json malformed in cnn branch";
        return false;
    }

    // 声学/CNN 融合权重（缺省 0.45，与 Kotlin 原版一致）
    const JsonValue* acoustic_weight = root.find("w_acoustic");
    w_acoustic_ = acoustic_weight ? acoustic_weight->as_double(0.45) : 0.45;

    // 结构自检：权重尺寸必须与 Kotlin 推理引擎期望的架构一致
    if (feature_names_.size() != 234 || scaler_mean_.size() != 234 ||
        scaler_scale_.size() != 234 ||
        logreg_coef_.size() != selected_indices_.size() * 3 ||
        logreg_intercept_.size() != 3 || fc_weight_.size() != 3 * 8192 || fc_bias_.size() != 3) {
        err = "model json weight sizes do not match expected architecture";
        return false;
    }
    err.clear();
    return true;
}

void ZmEngine::run_acoustic_pipeline(const float* samples, size_t sample_count,
                                     double acoustic_probs[3]) const {
    // 提取 234 维特征；键名与训练时对齐
    const std::unordered_map<std::string, double> feature_map =
        dsp::extract234_features(samples, sample_count);
    const size_t feature_count = feature_names_.size();

    // StandardScaler 标准化：z = (x - mean) / scale
    // 训练时没提供值或值非有限的特征按 0 处理（与 Kotlin 的 ?: 0.0 / isFinite 一致）
    std::vector<double> scaled_features(feature_count, 0.0);
    for (size_t feature_index = 0; feature_index < feature_count; ++feature_index) {
        const auto found = feature_map.find(feature_names_[feature_index]);
        double raw_value = (found != feature_map.end()) ? found->second : 0.0;
        if (!std::isfinite(raw_value)) raw_value = 0.0;
        const double scale_factor = scaler_scale_[feature_index] > 1e-12
                                        ? scaler_scale_[feature_index]
                                        : 1.0;
        scaled_features[feature_index] =
            (raw_value - scaler_mean_[feature_index]) / scale_factor;
    }

    // SelectKBest 特征选择 + 多分类逻辑回归（一对多系数按类别分行）
    const size_t selected_count = selected_indices_.size();
    double logits[3];
    for (int class_index = 0; class_index < 3; ++class_index) {
        double logit = logreg_intercept_[class_index];
        const size_t class_row_offset = static_cast<size_t>(class_index) * selected_count;
        for (size_t selected_index = 0; selected_index < selected_count; ++selected_index) {
            const int original_feature_index = selected_indices_[selected_index];
            logit += logreg_coef_[class_row_offset + selected_index] *
                     scaled_features[original_feature_index];
        }
        logits[class_index] = logit;
    }
    softmax3(logits, acoustic_probs);
}

void ZmEngine::run_spectrogram_cnn(const float* cleaned_samples, size_t sample_count,
                                   double cnn_probs[3]) const {
    // 输入：128 x 32 Mel 频谱图（1 通道）
    const std::vector<float> mel_input =
        dsp::compute_mel_spectrogram_128x32(cleaned_samples, sample_count);

    // 第一层：Conv2d(1 -> 16, k=3, pad=1) + BN + ReLU -> (16, 128, 32)
    std::vector<float> conv1_output =
        conv2d_3x3_pad1(mel_input.data(), 1, 128, 32, conv1_weight_.data(), conv1_bias_.data(), 16);
    batch_norm_relu_in_place(conv1_output.data(), 16, 128 * 32, bn1_weight_.data(),
                             bn1_bias_.data(), bn1_running_mean_.data(), bn1_running_var_.data());
    // 池化 1：MaxPool2d(2,2) -> (16, 64, 16)
    std::vector<float> pool1_output = max_pool_2x2(conv1_output, 16, 128, 32);

    // 第二层：Conv2d(16 -> 32, k=3, pad=1) + BN + ReLU -> (32, 64, 16)
    std::vector<float> conv2_output =
        conv2d_3x3_pad1(pool1_output.data(), 16, 64, 16, conv2_weight_.data(), conv2_bias_.data(), 32);
    batch_norm_relu_in_place(conv2_output.data(), 32, 64 * 16, bn2_weight_.data(),
                             bn2_bias_.data(), bn2_running_mean_.data(), bn2_running_var_.data());
    // 池化 2：MaxPool2d(2,2) -> (32, 32, 8) = 8192 维特征
    std::vector<float> pool2_output = max_pool_2x2(conv2_output, 32, 64, 16);

    // 全连接：Linear(8192 -> 3)，double 累加（与 Kotlin 一致）
    double logits[3];
    const size_t flattened_length = pool2_output.size();
    for (int class_index = 0; class_index < 3; ++class_index) {
        double logit = static_cast<double>(fc_bias_[class_index]);
        const size_t class_row_offset = static_cast<size_t>(class_index) * flattened_length;
        for (size_t element_index = 0; element_index < flattened_length; ++element_index) {
            logit += static_cast<double>(fc_weight_[class_row_offset + element_index]) *
                     pool2_output[element_index];
        }
        logits[class_index] = logit;
    }
    softmax3(logits, cnn_probs);
}

bool ZmEngine::analyze(const float* pcm_8k, size_t sample_count, bool noise_filter,
                       ZmAnalysis* out, std::string& err) const {
    if (!out) return false;
    if (sample_count == 0) {
        err = "empty audio input";
        return false;
    }
    const double raw_duration_sec = static_cast<double>(sample_count) / dsp::TARGET_SR;

    // 去噪管线（与 Kotlin analyzeAudio 一致：默认 denoise_audio，否则仅裁剪）
    std::vector<float> cleaned_samples;
    if (noise_filter) {
        cleaned_samples = dsp::denoise_audio(pcm_8k, sample_count);
    } else {
        cleaned_samples = dsp::trim_silence(pcm_8k, sample_count);
    }
    const double clean_duration_sec =
        static_cast<double>(cleaned_samples.size()) / dsp::TARGET_SR;

    // 基频：取有效范围（160~1950 Hz）内 YIN 结果的中位数；帧太少时用 450 Hz 兜底
    const std::vector<double> f0_contour =
        dsp::estimate_yin_pitch(cleaned_samples.data(), cleaned_samples.size());
    std::vector<double> valid_f0_values;
    for (double f0_hz : f0_contour) {
        if (f0_hz >= 160.0 && f0_hz <= 1950.0) valid_f0_values.push_back(f0_hz);
    }
    std::sort(valid_f0_values.begin(), valid_f0_values.end());
    const double median_pitch_hz =
        valid_f0_values.size() > 2 ? valid_f0_values[valid_f0_values.size() / 2] : 450.0;

    // 能量指标：帧 RMS 均值 + 峰值位置（相对进度）
    const std::vector<double> energy_frames =
        dsp::compute_rms_frames(cleaned_samples.data(), cleaned_samples.size(), 512, 128);
    double rms_energy_value = 0.05;  // 空帧时的兜底值（与 Kotlin 一致）
    size_t energy_peak_frame = 0;
    if (!energy_frames.empty()) {
        double rms_sum = 0.0;
        for (double frame_rms : energy_frames) rms_sum += frame_rms;
        rms_energy_value = rms_sum / energy_frames.size();
        double loudest_rms = energy_frames[0];
        for (size_t frame_index = 1; frame_index < energy_frames.size(); ++frame_index) {
            if (energy_frames[frame_index] > loudest_rms) {
                loudest_rms = energy_frames[frame_index];
                energy_peak_frame = frame_index;
            }
        }
    }
    const double energy_peak_pos =
        static_cast<double>(energy_peak_frame) /
        static_cast<double>(std::max<size_t>(1, energy_frames.size()));

    // 两分支推理 + 后期融合
    double acoustic_probs[3];
    run_acoustic_pipeline(pcm_8k, sample_count, acoustic_probs);
    double cnn_probs[3];
    run_spectrogram_cnn(cleaned_samples.data(), cleaned_samples.size(), cnn_probs);
    double fused_probs[3];
    for (int class_index = 0; class_index < 3; ++class_index) {
        fused_probs[class_index] = w_acoustic_ * acoustic_probs[class_index] +
                                   (1.0 - w_acoustic_) * cnn_probs[class_index];
    }

    // 找最高概率类别
    int winning_class = 0;
    for (int class_index = 1; class_index < 3; ++class_index) {
        if (fused_probs[class_index] > fused_probs[winning_class]) winning_class = class_index;
    }

    out->probs[0] = fused_probs[0];
    out->probs[1] = fused_probs[1];
    out->probs[2] = fused_probs[2];
    out->top_class = winning_class;
    out->confidence = fused_probs[winning_class];
    out->pitch_hz = median_pitch_hz;
    out->raw_duration_sec = raw_duration_sec;
    out->clean_duration_sec = clean_duration_sec;
    out->rms_energy = rms_energy_value;
    out->peak_pos = energy_peak_pos;
    const std::vector<float> waveform_values =
        dsp::compute_waveform_bars(cleaned_samples.data(), cleaned_samples.size(), 24);
    for (int bar_index = 0; bar_index < 24; ++bar_index) {
        out->waveform_bars[bar_index] =
            bar_index < static_cast<int>(waveform_values.size()) ? waveform_values[bar_index] : 0.0f;
    }

    err.clear();
    return true;
}

}  // namespace zhimiao
