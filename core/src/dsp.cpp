// zhimiao/core/src/dsp.cpp
//
// AudioDsp.kt（MIT）的 1:1 C++ 移植。注意：
//   - 计算顺序、帧长帧移、归一化细节全部与 Kotlin 原版保持一致；
//   - CNN 权重相关计算在 engine.cpp，此处仅负责信号处理；
//   - 一切函数/变量命名使用 snake_case，名字自解释。
#include "zhimiao/dsp.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace zhimiao {
namespace dsp {
namespace {

// ===========================================================================
// 滤波器
// ===========================================================================

// 二阶 IIR（biquad）直接 I 型滤波。
//   output[i] = b0*x[i] + b1*x[i-1] + b2*x[i-2] - a1*out[i-1] - a2*out[i-2]
// b0/b1/b2 为分子系数、a1/a2 为分母系数（传递函数记号，见调用处的推导）。
// 过去的输入/输出状态初始为 0（与 Kotlin 原版一致）。
std::vector<double> biquad_filter(const std::vector<double>& input_signal, double coeff_b0,
                                  double coeff_b1, double coeff_b2, double coeff_a1,
                                  double coeff_a2) {
    std::vector<double> output_signal(input_signal.size(), 0.0);
    double input_delayed_1 = 0.0;   // x[i-1]
    double input_delayed_2 = 0.0;   // x[i-2]
    double output_delayed_1 = 0.0;  // y[i-1]
    double output_delayed_2 = 0.0;  // y[i-2]
    for (size_t sample_index = 0; sample_index < input_signal.size(); ++sample_index) {
        const double current_input = input_signal[sample_index];
        const double current_output =
            coeff_b0 * current_input + coeff_b1 * input_delayed_1 +
            coeff_b2 * input_delayed_2 - coeff_a1 * output_delayed_1 -
            coeff_a2 * output_delayed_2;
        output_signal[sample_index] = current_output;
        input_delayed_2 = input_delayed_1;
        input_delayed_1 = current_input;
        output_delayed_2 = output_delayed_1;
        output_delayed_1 = current_output;
    }
    return output_signal;
}

// 70 Hz 二阶 Butterworth 高通 + filtfilt（正向 -> 反转 -> 正向 -> 反转）。
// filtfilt 做到零相位：猫叫这类宽基频信号不希望滤波引入相位失真。
// 系数由双线性变换（bilinear_k = tan(pi*fc/sr)）从模拟 Butterworth 原型推导。
std::vector<double> butterworth_high_pass_70hz(const std::vector<double>& input_signal,
                                               int sample_rate) {
    if (input_signal.size() < 12) return input_signal;  // 过短直接返回，避免滤波器暂态主导
    const double cutoff_hz = 70.0;
    const double bilinear_k = std::tan(M_PI * cutoff_hz / sample_rate);
    const double sqrt_two = std::sqrt(2.0);
    const double norm_factor = 1.0 / (1.0 + sqrt_two * bilinear_k + bilinear_k * bilinear_k);
    const double coeff_b0 = 1.0 * norm_factor;
    const double coeff_b1 = -2.0 * norm_factor;
    const double coeff_b2 = 1.0 * norm_factor;
    const double coeff_a1 = 2.0 * (bilinear_k * bilinear_k - 1.0) * norm_factor;
    const double coeff_a2 =
        (1.0 - sqrt_two * bilinear_k + bilinear_k * bilinear_k) * norm_factor;

    std::vector<double> forward_pass =
        biquad_filter(input_signal, coeff_b0, coeff_b1, coeff_b2, coeff_a1, coeff_a2);
    std::reverse(forward_pass.begin(), forward_pass.end());
    std::vector<double> backward_pass =
        biquad_filter(forward_pass, coeff_b0, coeff_b1, coeff_b2, coeff_a1, coeff_a2);
    std::reverse(backward_pass.begin(), backward_pass.end());
    return backward_pass;
}

// ===========================================================================
// 统计小工具
// ===========================================================================

// 总体标准差（除以 n，不是 n-1；与 Kotlin 一致）。
double std_dev(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    double mean_value = 0.0;
    for (double v : values) mean_value += v;
    mean_value /= values.size();
    double squared_diff_sum = 0.0;
    for (double v : values) squared_diff_sum += (v - mean_value) * (v - mean_value);
    return std::sqrt(squared_diff_sum / values.size());
}

double mean_of(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    double sum = 0.0;
    for (double v : values) sum += v;
    return sum / values.size();
}

// 偏度：三阶标准化矩，衡量能量包络的不对称性（如起音陡、衰减缓）。
double skewness(const std::vector<double>& values) {
    if (values.size() <= 3) return 0.0;
    const double mean_value = mean_of(values);
    const double spread = std_dev(values);
    if (spread < 1e-9) return 0.0;
    double cubed_z_sum = 0.0;
    for (double v : values) {
        const double z_score = (v - mean_value) / spread;
        cubed_z_sum += z_score * z_score * z_score;
    }
    return cubed_z_sum / values.size();
}

// 最小二乘线性回归斜率（x 归一化到 [0, n-1]）。用于 F0 轮廓的"上扬/回落"。
double linear_slope(const std::vector<double>& values) {
    if (values.size() < 2) return 0.0;
    const double point_count = static_cast<double>(values.size());
    const double x_mean = (point_count - 1.0) / 2.0;
    const double y_mean = mean_of(values);
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t point_index = 0; point_index < values.size(); ++point_index) {
        const double x_offset = static_cast<double>(point_index) - x_mean;
        numerator += x_offset * (values[point_index] - y_mean);
        denominator += x_offset * x_offset;
    }
    return denominator > 1e-12 ? numerator / denominator : 0.0;
}

// 三点曲率：2*(首 - 2*中 + 尾)，衡量 F0 轮廓的"拱形/凹形"程度。
double quadratic_curvature(const std::vector<double>& values) {
    if (values.size() < 3) return 0.0;
    const double first_value = values.front();
    const double middle_value = values[values.size() / 2];
    const double last_value = values.back();
    return 2.0 * (first_value - 2.0 * middle_value + last_value);
}

// 线性插值百分位数（要求输入已升序排序）。
double percentile(const std::vector<double>& sorted_values, double percent) {
    if (sorted_values.empty()) return 0.0;
    const double rank_index = (percent / 100.0) * (sorted_values.size() - 1);
    const size_t lower_index = static_cast<size_t>(std::floor(rank_index));
    const size_t upper_index = static_cast<size_t>(std::ceil(rank_index));
    const double interpolation_fraction = rank_index - static_cast<double>(lower_index);
    if (lower_index >= sorted_values.size()) return sorted_values.back();
    if (upper_index >= sorted_values.size()) upper_index = sorted_values.size() - 1;
    return sorted_values[lower_index] * (1.0 - interpolation_fraction) +
           sorted_values[upper_index] * interpolation_fraction;
}

// 一阶差分（delta）：(下一帧 - 上一帧) * 0.5，边界处用相邻帧补。
// 输入按行主序存储：matrix[row_index * column_count + column_index]。
std::vector<double> compute_delta(const std::vector<double>& matrix, int row_count,
                                  int column_count) {
    std::vector<double> output(matrix.size(), 0.0);
    for (int row_index = 0; row_index < row_count; ++row_index) {
        for (int column_index = 0; column_index < column_count; ++column_index) {
            const int previous_column = std::max(0, column_index - 1);
            const int next_column = std::min(column_count - 1, column_index + 1);
            output[row_index * column_count + column_index] =
                (matrix[row_index * column_count + next_column] -
                 matrix[row_index * column_count + previous_column]) * 0.5;
        }
    }
    return output;
}

// ===========================================================================
// FFT / STFT
// ===========================================================================

// Radix-2 Cooley-Tukey 就地 FFT，fft_size 必须是 2 的幂。
// 旋转因子按级递推（twiddle 复数乘法累乘），与 Kotlin 原版一致。
void fft_radix2(std::vector<double>& fft_real, std::vector<double>& fft_imag) {
    const int fft_size = static_cast<int>(fft_real.size());

    // 位反转置换（bit reversal permutation）
    int swap_index = 0;
    for (int element_index = 1; element_index < fft_size; ++element_index) {
        int bit_mask = fft_size >> 1;
        while (swap_index & bit_mask) {
            swap_index ^= bit_mask;
            bit_mask >>= 1;
        }
        swap_index ^= bit_mask;
        if (element_index < swap_index) {
            std::swap(fft_real[element_index], fft_real[swap_index]);
            std::swap(fft_imag[element_index], fft_imag[swap_index]);
        }
    }

    // 蝶形运算，按块长度 2, 4, 8, ... , fft_size 逐级合并
    int block_length = 2;
    while (block_length <= fft_size) {
        const double stage_angle = -2.0 * M_PI / block_length;
        const double stage_twiddle_real = std::cos(stage_angle);
        const double stage_twiddle_imag = std::sin(stage_angle);
        for (int block_start = 0; block_start < fft_size; block_start += block_length) {
            double twiddle_real = 1.0;
            double twiddle_imag = 0.0;
            const int half_block = block_length / 2;
            for (int butterfly_index = 0; butterfly_index < half_block; ++butterfly_index) {
                const int upper_index = block_start + butterfly_index;
                const int lower_index = upper_index + half_block;
                // 蝶形：上 = a + w*b，下 = a - w*b
                const double upper_real = fft_real[upper_index];
                const double upper_imag = fft_imag[upper_index];
                const double lower_real =
                    fft_real[lower_index] * twiddle_real - fft_imag[lower_index] * twiddle_imag;
                const double lower_imag =
                    fft_real[lower_index] * twiddle_imag + fft_imag[lower_index] * twiddle_real;
                fft_real[upper_index] = upper_real + lower_real;
                fft_imag[upper_index] = upper_imag + lower_imag;
                fft_real[lower_index] = upper_real - lower_real;
                fft_imag[lower_index] = upper_imag - lower_imag;
                // 旋转因子递推到下一个 butterfly
                const double next_twiddle_real =
                    twiddle_real * stage_twiddle_real - twiddle_imag * stage_twiddle_imag;
                twiddle_imag =
                    twiddle_real * stage_twiddle_imag + twiddle_imag * stage_twiddle_real;
                twiddle_real = next_twiddle_real;
            }
        }
        block_length <<= 1;
    }
}

// Hann 窗：0.5 * (1 - cos(2*pi*i/n))。
std::vector<double> hann_window(int window_length) {
    std::vector<double> window(window_length);
    for (int tap_index = 0; tap_index < window_length; ++tap_index) {
        window[tap_index] = 0.5 * (1.0 - std::cos(2.0 * M_PI * tap_index / window_length));
    }
    return window;
}

// 短时傅里叶变换 -> 功率谱（|X|^2）。
// 输出 spectrogram[bin_index][frame_index]（与 Kotlin 的 bins x frames 布局一致）。
// center=true 时两端各补 n_fft/2 个零，帧数 = 1 + (补零后长度 - n_fft) / hop。
void stft_power_spectrogram(const float* samples, size_t sample_count, int n_fft, int hop_length,
                            bool center, std::vector<std::vector<double>>& spectrogram) {
    std::vector<float> padded;
    if (center) {
        const size_t pad_samples = n_fft / 2;
        padded.assign(sample_count + 2 * pad_samples, 0.0f);
        for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
            padded[pad_samples + sample_index] = samples[sample_index];
        }
    } else {
        if (sample_count >= static_cast<size_t>(n_fft)) {
            padded.assign(samples, samples + sample_count);
        } else {
            padded.assign(n_fft, 0.0f);  // 过短补零凑满一帧
            for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
                padded[sample_index] = samples[sample_index];
            }
        }
    }
    // 注意：与 Kotlin 相同的有符号整数除法（toward zero），防止下溢。
    const long length_diff = static_cast<long>(padded.size()) - n_fft;
    const int frame_count = std::max(1, 1 + static_cast<int>(length_diff / hop_length));
    const int bin_count = n_fft / 2 + 1;
    const std::vector<double> window = hann_window(n_fft);
    std::vector<double> fft_real(n_fft);
    std::vector<double> fft_imag(n_fft);
    spectrogram.assign(bin_count, std::vector<double>(frame_count, 0.0));

    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        const size_t frame_start = static_cast<size_t>(frame_index) * hop_length;
        std::fill(fft_real.begin(), fft_real.end(), 0.0);
        std::fill(fft_imag.begin(), fft_imag.end(), 0.0);
        for (int tap_index = 0; tap_index < n_fft; ++tap_index) {
            const double windowed_sample =
                (frame_start + static_cast<size_t>(tap_index) < padded.size())
                    ? padded[frame_start + tap_index]
                    : 0.0;
            fft_real[tap_index] = windowed_sample * window[tap_index];
        }
        fft_radix2(fft_real, fft_imag);
        for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
            spectrogram[bin_index][frame_index] =
                fft_real[bin_index] * fft_real[bin_index] +
                fft_imag[bin_index] * fft_imag[bin_index];
        }
    }
}

// ===========================================================================
// Mel 滤波器组（Slaney 公式）
// ===========================================================================

// Hz -> Mel，Slaney 版分段公式：
//   1000 Hz 以下线性（每 Mel 对应 200/3 Hz），以上对数（斜率 ln(6.4)/27）。
double hz_to_mel_slaney(double frequency_hz) {
    const double linear_step_hz = 200.0 / 3.0;
    const double linear_log_boundary_hz = 1000.0;
    const double boundary_mel = linear_log_boundary_hz / linear_step_hz;
    const double log_step = std::log(6.4) / 27.0;
    if (frequency_hz >= linear_log_boundary_hz) {
        return boundary_mel + std::log(frequency_hz / linear_log_boundary_hz) / log_step;
    }
    return frequency_hz / linear_step_hz;
}

// Mel -> Hz（上式的逆变换）。
double mel_to_hz_slaney(double mel_value) {
    const double linear_step_hz = 200.0 / 3.0;
    const double linear_log_boundary_hz = 1000.0;
    const double boundary_mel = linear_log_boundary_hz / linear_step_hz;
    const double log_step = std::log(6.4) / 27.0;
    if (mel_value >= boundary_mel) {
        return linear_log_boundary_hz * std::exp(log_step * (mel_value - boundary_mel));
    }
    return linear_step_hz * mel_value;
}

// 构建 Mel 三角滤波器组 weights[mel_index][bin_index]：
//   n_mels + 2 个等 Mel 间距的转折点，相邻三点组成一个三角窗；
//   area_norm = 2/(右端频率 - 左端频率) 做面积归一化（Slaney 风格）。
std::vector<std::vector<double>> build_mel_filterbank(int sample_rate, int n_fft, int mel_count) {
    const int bin_count = n_fft / 2 + 1;
    const double max_frequency_hz = sample_rate / 2.0;
    const double mel_min = hz_to_mel_slaney(0.0);
    const double mel_max = hz_to_mel_slaney(max_frequency_hz);
    std::vector<double> mel_points(mel_count + 2);
    std::vector<double> hz_points(mel_count + 2);
    for (int point_index = 0; point_index <= mel_count + 1; ++point_index) {
        mel_points[point_index] =
            mel_min + point_index * (mel_max - mel_min) / (mel_count + 1);
        hz_points[point_index] = mel_to_hz_slaney(mel_points[point_index]);
    }
    std::vector<double> bin_frequencies(bin_count);
    for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
        bin_frequencies[bin_index] =
            bin_index * (sample_rate / 2.0) / (bin_count - 1);
    }

    std::vector<std::vector<double>> filter_weights(mel_count,
                                                    std::vector<double>(bin_count, 0.0));
    for (int mel_index = 0; mel_index < mel_count; ++mel_index) {
        const double triangle_left_hz = hz_points[mel_index];
        const double triangle_center_hz = hz_points[mel_index + 1];
        const double triangle_right_hz = hz_points[mel_index + 2];
        const double area_norm =
            2.0 / std::max(1e-9, triangle_right_hz - triangle_left_hz);
        for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
            const double frequency_hz = bin_frequencies[bin_index];
            // 三角形左右斜边的高度，负值截为 0，最终取左右的最小值
            const double left_slope =
                (frequency_hz - triangle_left_hz) /
                std::max(1e-9, triangle_center_hz - triangle_left_hz);
            const double right_slope =
                (triangle_right_hz - frequency_hz) /
                std::max(1e-9, triangle_right_hz - triangle_center_hz);
            filter_weights[mel_index][bin_index] =
                std::max(0.0, std::min(left_slope, right_slope)) * area_norm;
        }
    }
    return filter_weights;
}

}  // namespace

// ===========================================================================
// 公开 API 实现
// ===========================================================================

std::vector<float> resample_linear(const float* input_samples, size_t sample_count,
                                   int source_rate, int target_rate) {
    if (source_rate == target_rate || sample_count == 0) {
        return std::vector<float>(input_samples, input_samples + sample_count);
    }
    const double rate_ratio = static_cast<double>(source_rate) / target_rate;
    const size_t output_length =
        std::max<size_t>(1, static_cast<size_t>(sample_count / rate_ratio));
    std::vector<float> output_samples(output_length);
    for (size_t output_index = 0; output_index < output_length; ++output_index) {
        const double read_position = output_index * rate_ratio;
        size_t read_index = static_cast<size_t>(read_position);
        if (read_index > sample_count - 1) read_index = sample_count - 1;
        const float interpolation_fraction =
            static_cast<float>(read_position - read_index);
        const float next_sample =
            (read_index + 1 < sample_count) ? input_samples[read_index + 1]
                                            : input_samples[read_index];
        output_samples[output_index] =
            input_samples[read_index] * (1.0f - interpolation_fraction) +
            next_sample * interpolation_fraction;
    }
    return output_samples;
}

std::vector<float> resample_linear(const std::vector<float>& input_samples, int source_rate,
                                   int target_rate) {
    return resample_linear(input_samples.data(), input_samples.size(), source_rate, target_rate);
}

std::vector<float> trim_silence(const float* samples, size_t sample_count, double top_db,
                                int frame_length, int hop_length) {
    if (sample_count <= static_cast<size_t>(frame_length)) {
        return std::vector<float>(samples, samples + sample_count);
    }
    const std::vector<double> frame_rms_values =
        compute_rms_frames(samples, sample_count, frame_length, hop_length);
    if (frame_rms_values.empty()) return std::vector<float>(samples, samples + sample_count);

    // 阈值 = 峰值帧 RMS 衰减 top_db dB
    const double peak_rms =
        *std::max_element(frame_rms_values.begin(), frame_rms_values.end());
    if (peak_rms <= 1e-9) return std::vector<float>(samples, samples + sample_count);
    const double silence_threshold = peak_rms * std::pow(10.0, -top_db / 20.0);

    // 找到所有超阈值帧的最早/最晚出现位置
    int first_loud_frame = -1;
    int last_loud_frame = -1;
    for (size_t frame_index = 0; frame_index < frame_rms_values.size(); ++frame_index) {
        if (frame_rms_values[frame_index] >= silence_threshold) {
            if (first_loud_frame == -1) {
                first_loud_frame = static_cast<int>(frame_index);
            }
            last_loud_frame = static_cast<int>(frame_index);
        }
    }
    if (first_loud_frame == -1) return std::vector<float>(samples, samples + sample_count);

    // 换算回样本下标；结束点额外带上最后一整帧的长度
    const size_t trimmed_start =
        std::min<long>(std::max(0L, static_cast<long>(first_loud_frame) * hop_length),
                       static_cast<long>(sample_count) - 1);
    const size_t trimmed_end = std::min<long>(
        std::max(static_cast<long>(trimmed_start) + 1,
                 static_cast<long>(last_loud_frame) * hop_length + frame_length),
        static_cast<long>(sample_count));
    return std::vector<float>(samples + trimmed_start, samples + trimmed_end);
}

std::vector<float> trim_silence(const std::vector<float>& samples, double top_db,
                                int frame_length, int hop_length) {
    return trim_silence(samples.data(), samples.size(), top_db, frame_length, hop_length);
}

std::vector<float> denoise_audio(const float* samples, size_t sample_count, int sample_rate) {
    if (sample_count == 0) return {};

    // 第 1 步：去直流偏移
    double dc_offset = 0.0;
    for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
        dc_offset += samples[sample_index];
    }
    dc_offset /= static_cast<double>(sample_count);
    std::vector<double> dc_removed(sample_count);
    for (size_t sample_index = 0; sample_index < sample_count; ++sample_index) {
        dc_removed[sample_index] = samples[sample_index] - dc_offset;
    }

    // 第 2 步：70 Hz 高通（零相位 filtfilt）
    const std::vector<double> filtered =
        butterworth_high_pass_70hz(dc_removed, sample_rate);
    std::vector<float> filtered_float(filtered.size());
    for (size_t sample_index = 0; sample_index < filtered.size(); ++sample_index) {
        filtered_float[sample_index] = static_cast<float>(filtered[sample_index]);
    }

    // 第 3 步：静音裁剪；剩余过短（不足 0.25 秒）则放弃裁剪结果
    std::vector<float> trimmed = trim_silence(filtered_float, 25.0);
    if (trimmed.size() >= static_cast<size_t>(sample_rate * 0.25)) return trimmed;
    return filtered_float;
}

std::vector<float> denoise_audio(const std::vector<float>& samples, int sample_rate) {
    return denoise_audio(samples.data(), samples.size(), sample_rate);
}

std::vector<double> compute_rms_frames(const float* samples, size_t sample_count,
                                       int frame_length, int hop_length) {
    if (sample_count == 0) return {0.0};
    // Kotlin: max(1, 1 + (y.size - frame_length) / hop_length)
    // 用有符号 long 做减法/除法，避免 size_t 下溢回绕。
    const long length_diff = static_cast<long>(sample_count) - frame_length;
    const int frame_count = std::max(1, 1 + static_cast<int>(length_diff / hop_length));
    std::vector<double> frame_rms_values(frame_count, 0.0);
    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        const size_t frame_start = static_cast<size_t>(frame_index) * hop_length;
        const size_t frame_end =
            std::min(sample_count, frame_start + static_cast<size_t>(frame_length));
        double square_sum = 0.0;
        for (size_t sample_index = frame_start; sample_index < frame_end; ++sample_index) {
            const double sample_value = samples[sample_index];
            square_sum += sample_value * sample_value;
        }
        frame_rms_values[frame_index] =
            std::sqrt(square_sum / static_cast<double>(std::max<size_t>(1, frame_end - frame_start)));
    }
    return frame_rms_values;
}

std::vector<double> compute_zcr_frames(const float* samples, size_t sample_count,
                                       int frame_length, int hop_length) {
    const long length_diff = static_cast<long>(sample_count) - frame_length;
    const int frame_count = std::max(1, 1 + static_cast<int>(length_diff / hop_length));
    std::vector<double> frame_zcr_values(frame_count, 0.0);
    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        const size_t frame_start = static_cast<size_t>(frame_index) * hop_length;
        const size_t frame_end =
            std::min(sample_count, frame_start + static_cast<size_t>(frame_length));
        int zero_crossings = 0;
        for (size_t sample_index = frame_start + 1; sample_index < frame_end; ++sample_index) {
            if ((samples[sample_index] >= 0.0f && samples[sample_index - 1] < 0.0f) ||
                (samples[sample_index] < 0.0f && samples[sample_index - 1] >= 0.0f)) {
                ++zero_crossings;
            }
        }
        frame_zcr_values[frame_index] =
            static_cast<double>(zero_crossings) /
            static_cast<double>(std::max<size_t>(1, frame_end - frame_start));
    }
    return frame_zcr_values;
}

std::vector<double> estimate_yin_pitch(const float* samples, size_t sample_count,
                                       int sample_rate, double pitch_min_hz, double pitch_max_hz,
                                       int frame_length, int hop_length) {
    if (sample_count < static_cast<size_t>(frame_length)) return {};

    // 周期候选范围：lag = sample_rate / f0，即 [sr/f_max, sr/f_min]
    const int lag_min = std::max(2, static_cast<int>(sample_rate / pitch_max_hz));
    const int lag_max =
        std::min(frame_length / 2 - 1, static_cast<int>(sample_rate / pitch_min_hz));
    if (lag_max <= lag_min) return {};

    const long length_diff = static_cast<long>(sample_count) - frame_length;
    const int frame_count = std::max(1, 1 + static_cast<int>(length_diff / hop_length));
    std::vector<double> pitch_per_frame(frame_count, 0.0);
    std::vector<double> difference_fn(lag_max + 1, 0.0);   // YIN 差分函数 d(lag)
    std::vector<double> cmnd_values(lag_max + 1, 0.0);     // 累计均值归一化差分 d'(lag)
    const int comparison_length = frame_length - lag_max;

    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        const size_t frame_start = static_cast<size_t>(frame_index) * hop_length;
        if (frame_start + static_cast<size_t>(frame_length) > sample_count) break;

        // 差分函数 d(lag) = sum_j (x[j] - x[j+lag])^2
        std::fill(difference_fn.begin(), difference_fn.end(), 0.0);
        for (int lag = 1; lag <= lag_max; ++lag) {
            double squared_diff_sum = 0.0;
            for (int sample_offset = 0; sample_offset < comparison_length; ++sample_offset) {
                const double sample_diff =
                    samples[frame_start + sample_offset] -
                    samples[frame_start + sample_offset + lag];
                squared_diff_sum += sample_diff * sample_diff;
            }
            difference_fn[lag] = squared_diff_sum;
        }

        // 累计均值归一化差分 d'(lag) = d(lag) * lag / cumsum(d(1..lag))
        cmnd_values[0] = 1.0;
        double cumulative_sum = 0.0;
        for (int lag = 1; lag <= lag_max; ++lag) {
            cumulative_sum += difference_fn[lag];
            cmnd_values[lag] =
                cumulative_sum > 0.0 ? difference_fn[lag] * lag / cumulative_sum : 1.0;
        }

        // 第一个低于阈值 0.15 的谷底；沿下降方向走到局部最小
        int chosen_lag = -1;
        for (int lag = lag_min; lag <= lag_max; ++lag) {
            if (cmnd_values[lag] < 0.15) {
                int local_minimum_lag = lag;
                while (local_minimum_lag + 1 <= lag_max &&
                       cmnd_values[local_minimum_lag + 1] < cmnd_values[local_minimum_lag]) {
                    ++local_minimum_lag;
                }
                chosen_lag = local_minimum_lag;
                break;
            }
        }
        // 无命中：退化为 CMND 全局最小值
        if (chosen_lag == -1) {
            double smallest_cmnd = 1e300;
            for (int lag = lag_min; lag <= lag_max; ++lag) {
                if (cmnd_values[lag] < smallest_cmnd) {
                    smallest_cmnd = cmnd_values[lag];
                    chosen_lag = lag;
                }
            }
        }
        pitch_per_frame[frame_index] =
            chosen_lag > 0 ? sample_rate / static_cast<double>(chosen_lag) : 0.0;
    }
    return pitch_per_frame;
}

std::vector<float> compute_mel_spectrogram_128x32(const float* cleaned_samples,
                                                  size_t sample_count, int sample_rate) {
    // 补零/截断到固定 2 秒（CNN 输入长度是固定的）
    std::vector<float> fixed_length(TARGET_SAMPLES, 0.0f);
    const size_t copy_length = std::min(sample_count, static_cast<size_t>(TARGET_SAMPLES));
    std::copy(cleaned_samples, cleaned_samples + copy_length, fixed_length.begin());

    const int n_fft = 2048;
    const int hop_length = 512;
    const int mel_count = 128;
    std::vector<std::vector<double>> power_spectrogram;
    stft_power_spectrogram(fixed_length.data(), fixed_length.size(), n_fft, hop_length,
                           /*center=*/true, power_spectrogram);
    const std::vector<std::vector<double>> mel_filterbank =
        build_mel_filterbank(sample_rate, n_fft, mel_count);
    const int time_frame_count = std::min(32, static_cast<int>(power_spectrogram[0].size()));
    const int bin_count = static_cast<int>(power_spectrogram.size());

    // Mel 能量（行主序：mel_index * 32 + frame_index），同时记录全局最大值用于 dB 基准
    std::vector<double> mel_energies(mel_count * 32, 0.0);
    double max_mel_energy = 1e-10;
    for (int mel_index = 0; mel_index < mel_count; ++mel_index) {
        const auto& filter_weights = mel_filterbank[mel_index];
        for (int frame_index = 0; frame_index < time_frame_count; ++frame_index) {
            double mel_energy = 0.0;
            for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
                mel_energy += filter_weights[bin_index] * power_spectrogram[bin_index][frame_index];
            }
            mel_energies[mel_index * 32 + frame_index] = mel_energy;
            if (mel_energy > max_mel_energy) max_mel_energy = mel_energy;
        }
    }

    // 相对 dB（下限 -80），再 min-max 归一化到 [0,1]
    std::vector<double> mel_db_values(mel_count * 32, 0.0);
    double lowest_db = 1e300;
    double highest_db = -1e300;
    for (size_t value_index = 0; value_index < mel_energies.size(); ++value_index) {
        const double power_ratio =
            std::max(1e-10, mel_energies[value_index]) / max_mel_energy;
        const double db_value = std::max(-80.0, 10.0 * std::log10(power_ratio));
        mel_db_values[value_index] = db_value;
        lowest_db = std::min(lowest_db, db_value);
        highest_db = std::max(highest_db, db_value);
    }
    const double db_range = (highest_db - lowest_db) + 1e-6;
    std::vector<float> normalized_output(mel_db_values.size());
    for (size_t value_index = 0; value_index < mel_db_values.size(); ++value_index) {
        normalized_output[value_index] =
            static_cast<float>((mel_db_values[value_index] - lowest_db) / db_range);
    }
    return normalized_output;
}

std::vector<float> compute_waveform_bars(const float* samples, size_t sample_count,
                                         int bar_count) {
    if (sample_count == 0) return std::vector<float>(bar_count, 0.15f);
    const int samples_per_bar = std::max(1, static_cast<int>(sample_count) / bar_count);
    std::vector<float> bar_values;
    bar_values.reserve(bar_count);
    float peak_bar_rms = 1e-6f;
    for (int bar_index = 0; bar_index < bar_count; ++bar_index) {
        const size_t segment_start =
            std::min<size_t>(static_cast<size_t>(bar_index) * samples_per_bar, sample_count - 1);
        const size_t segment_end =
            std::min<size_t>(static_cast<size_t>(bar_index + 1) * samples_per_bar, sample_count);
        float square_sum = 0.0f;
        for (size_t sample_index = segment_start; sample_index < segment_end; ++sample_index) {
            square_sum += samples[sample_index] * samples[sample_index];
        }
        const float segment_rms =
            std::sqrt(square_sum / static_cast<float>(std::max<size_t>(1, segment_end - segment_start)));
        if (segment_rms > peak_bar_rms) peak_bar_rms = segment_rms;
        bar_values.push_back(segment_rms);
    }
    // 按峰值归一化，并夹在 [0.12, 1.0]，让静音段也有可见的最小高度
    for (float& bar_value : bar_values) {
        float normalized_value = bar_value / peak_bar_rms;
        if (normalized_value < 0.12f) normalized_value = 0.12f;
        if (normalized_value > 1.0f) normalized_value = 1.0f;
        bar_value = normalized_value;
    }
    return bar_values;
}

std::unordered_map<std::string, double> extract234_features(const float* samples,
                                                            size_t sample_count,
                                                            int sample_rate) {
    std::unordered_map<std::string, double> feature_map;
    feature_map.reserve(250);
    if (sample_count == 0) return feature_map;

    const double raw_duration_sec = static_cast<double>(sample_count) / sample_rate;

    // 主体分析信号：静音裁剪后的信号（过短则用原始信号兜底）
    std::vector<float> trimmed_samples = trim_silence(samples, sample_count, 25.0);
    if (trimmed_samples.size() < static_cast<size_t>(sample_rate * 0.2)) {
        trimmed_samples.assign(samples, samples + sample_count);
    }
    // 动态特征（第 7 组）用的信号：完整去噪后的信号
    const std::vector<float> cleaned_samples = denoise_audio(samples, sample_count, sample_rate);

    // ---------------- 1. 时域 / 能量 ----------------
    const double duration_sec = static_cast<double>(trimmed_samples.size()) / sample_rate;
    feature_map["duration"] = duration_sec;
    feature_map["duration_ratio"] = duration_sec / (raw_duration_sec + 1e-6);

    const std::vector<double> frame_rms =
        compute_rms_frames(trimmed_samples.data(), trimmed_samples.size(), 512, 256);
    feature_map["rms_mean"] = mean_of(frame_rms);
    feature_map["rms_std"] = std_dev(frame_rms);
    feature_map["rms_max"] =
        frame_rms.empty() ? 0.0 : *std::max_element(frame_rms.begin(), frame_rms.end());
    feature_map["rms_skew"] = skewness(frame_rms);

    const std::vector<double> frame_zcr =
        compute_zcr_frames(trimmed_samples.data(), trimmed_samples.size(), 512, 256);
    feature_map["zcr_mean"] = mean_of(frame_zcr);
    feature_map["zcr_std"] = std_dev(frame_zcr);

    // ---------------- 2. 频谱形状（n_fft=512, hop=256） ----------------
    const int n_fft = 512;
    const int hop_length = 256;
    std::vector<std::vector<double>> power_spectrogram;
    stft_power_spectrogram(trimmed_samples.data(), trimmed_samples.size(), n_fft, hop_length,
                           /*center=*/true, power_spectrogram);
    const int bin_count = static_cast<int>(power_spectrogram.size());
    const int frame_count = static_cast<int>(power_spectrogram[0].size());
    std::vector<double> bin_frequencies(bin_count);
    for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
        bin_frequencies[bin_index] = bin_index * (sample_rate / 2.0) / (bin_count - 1);
    }

    // 幅度谱（行主序 magnitude_spectrogram[bin * frame_count + frame]），
    // 供谱质心/带宽/对比度等多处复用
    std::vector<double> magnitude_spectrogram(static_cast<size_t>(bin_count) * frame_count);
    for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
        for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
            magnitude_spectrogram[static_cast<size_t>(bin_index) * frame_count + frame_index] =
                std::sqrt(std::max(0.0, power_spectrogram[bin_index][frame_index]));
        }
    }

    // 逐帧：谱质心 / 谱带宽 / 85% 与 95% 滚降点 / 谱平坦度
    std::vector<double> centroid_per_frame(frame_count, 0.0);
    std::vector<double> bandwidth_per_frame(frame_count, 0.0);
    std::vector<double> rolloff85_per_frame(frame_count, 0.0);
    std::vector<double> rolloff95_per_frame(frame_count, 0.0);
    std::vector<double> flatness_per_frame(frame_count, 0.0);

    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        double magnitude_sum = 0.0;
        double weighted_frequency_sum = 0.0;
        double log_energy_sum = 0.0;
        double power_sum = 0.0;
        double frame_total_energy = 0.0;
        for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
            const double magnitude =
                magnitude_spectrogram[static_cast<size_t>(bin_index) * frame_count + frame_index];
            const double power = power_spectrogram[bin_index][frame_index] + 1e-12;
            magnitude_sum += magnitude;
            weighted_frequency_sum += bin_frequencies[bin_index] * magnitude;
            log_energy_sum += std::log(power);
            power_sum += power;
            frame_total_energy += power;
        }
        // 谱质心：频率的幅度加权平均（音色"明亮度"）
        const double frame_centroid =
            magnitude_sum > 1e-12 ? weighted_frequency_sum / magnitude_sum : 0.0;
        centroid_per_frame[frame_index] = frame_centroid;

        // 谱带宽：频率围绕质心的二阶矩（标准差形式）
        // 滚降点：能量累计首次达到 85% / 95% 的频率
        double bandwidth_sum = 0.0;
        double cumulative_energy = 0.0;
        double rolloff85_hz = bin_frequencies.back();
        double rolloff95_hz = bin_frequencies.back();
        bool rolloff85_found = false;
        bool rolloff95_found = false;
        for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
            const double magnitude =
                magnitude_spectrogram[static_cast<size_t>(bin_index) * frame_count + frame_index];
            const double frequency_hz = bin_frequencies[bin_index];
            bandwidth_sum += magnitude * (frequency_hz - frame_centroid) *
                             (frequency_hz - frame_centroid);
            cumulative_energy += power_spectrogram[bin_index][frame_index] + 1e-12;
            if (!rolloff85_found && cumulative_energy >= 0.85 * frame_total_energy) {
                rolloff85_hz = frequency_hz;
                rolloff85_found = true;
            }
            if (!rolloff95_found && cumulative_energy >= 0.95 * frame_total_energy) {
                rolloff95_hz = frequency_hz;
                rolloff95_found = true;
            }
        }
        bandwidth_per_frame[frame_index] =
            magnitude_sum > 1e-12 ? std::sqrt(bandwidth_sum / magnitude_sum) : 0.0;
        rolloff85_per_frame[frame_index] = rolloff85_hz;
        rolloff95_per_frame[frame_index] = rolloff95_hz;

        // 谱平坦度：几何均值 / 算术均值，1 ≈ 白噪声，小值 ≈ 调性信号
        const double geometric_mean = std::exp(log_energy_sum / bin_count);
        const double arithmetic_mean = power_sum / bin_count;
        flatness_per_frame[frame_index] =
            arithmetic_mean > 1e-12 ? geometric_mean / arithmetic_mean : 0.0;
    }

    feature_map["cent_mean"] = mean_of(centroid_per_frame);
    feature_map["cent_std"] = std_dev(centroid_per_frame);
    feature_map["cent_min"] =
        centroid_per_frame.empty()
            ? 0.0
            : *std::min_element(centroid_per_frame.begin(), centroid_per_frame.end());
    feature_map["cent_max"] =
        centroid_per_frame.empty()
            ? 0.0
            : *std::max_element(centroid_per_frame.begin(), centroid_per_frame.end());

    feature_map["bw_mean"] = mean_of(bandwidth_per_frame);
    feature_map["bw_std"] = std_dev(bandwidth_per_frame);

    feature_map["rolloff85_mean"] = mean_of(rolloff85_per_frame);
    feature_map["rolloff85_std"] = std_dev(rolloff85_per_frame);

    feature_map["rolloff95_mean"] = mean_of(rolloff95_per_frame);
    feature_map["rolloff95_std"] = std_dev(rolloff95_per_frame);

    feature_map["flatness_mean"] = mean_of(flatness_per_frame);
    feature_map["flatness_std"] = std_dev(flatness_per_frame);

    // ---------------- 3. 谱对比度（5 个频带） ----------------
    // 每带内取幅度最低 20% 与最高 20% 均值之比（dB），衡量"谷-峰"结构。
    // 频带边界（Hz）：0-100-200-400-800-4001。
    const double band_edges_hz[6] = {0.0, 100.0, 200.0, 400.0, 800.0, 4001.0};
    std::vector<double> band_bin_magnitudes;
    for (int band_index = 0; band_index < 5; ++band_index) {
        const double band_lower_hz = band_edges_hz[band_index];
        const double band_upper_hz = band_edges_hz[band_index + 1];
        std::vector<double> band_contrast_per_frame(frame_count, 0.0);
        for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
            band_bin_magnitudes.clear();
            for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
                const double frequency_hz = bin_frequencies[bin_index];
                if (frequency_hz >= band_lower_hz && frequency_hz < band_upper_hz) {
                    band_bin_magnitudes.push_back(
                        magnitude_spectrogram[static_cast<size_t>(bin_index) * frame_count +
                                              frame_index]);
                }
            }
            if (band_bin_magnitudes.size() >= 2) {
                std::sort(band_bin_magnitudes.begin(), band_bin_magnitudes.end());
                const size_t quartile_count =
                    std::max<size_t>(1, static_cast<size_t>(band_bin_magnitudes.size() * 0.2));
                double valley_mean = 0.0;
                double peak_mean = 0.0;
                for (size_t bin_rank = 0; bin_rank < quartile_count; ++bin_rank) {
                    valley_mean += band_bin_magnitudes[bin_rank];
                }
                valley_mean /= static_cast<double>(quartile_count);
                for (size_t bin_rank = band_bin_magnitudes.size() - quartile_count;
                     bin_rank < band_bin_magnitudes.size(); ++bin_rank) {
                    peak_mean += band_bin_magnitudes[bin_rank];
                }
                peak_mean /= static_cast<double>(quartile_count);
                band_contrast_per_frame[frame_index] =
                    10.0 * std::log10((peak_mean + 1e-9) / (valley_mean + 1e-9));
            }
        }
        feature_map["contrast_mean_" + std::to_string(band_index)] =
            mean_of(band_contrast_per_frame);
        feature_map["contrast_std_" + std::to_string(band_index)] =
            std_dev(band_contrast_per_frame);
    }

    // ---------------- 4. MFCC（20 系数 + delta + delta2） ----------------
    const int mfcc_mel_count = 40;
    const std::vector<std::vector<double>> mfcc_mel_filterbank =
        build_mel_filterbank(sample_rate, n_fft, mfcc_mel_count);
    std::vector<double> mel_log_energies(static_cast<size_t>(mfcc_mel_count) * frame_count, 0.0);
    double max_mel_energy = 1e-10;
    for (int mel_index = 0; mel_index < mfcc_mel_count; ++mel_index) {
        const auto& filter_weights = mfcc_mel_filterbank[mel_index];
        for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
            double mel_energy = 0.0;
            for (int bin_index = 0; bin_index < bin_count; ++bin_index) {
                mel_energy += filter_weights[bin_index] * power_spectrogram[bin_index][frame_index];
            }
            mel_log_energies[static_cast<size_t>(mel_index) * frame_count + frame_index] =
                mel_energy;
            if (mel_energy > max_mel_energy) max_mel_energy = mel_energy;
        }
    }
    // 相对 dB 归一（同 Mel 谱图逻辑：除以全局最大，下限 -80 dB）
    for (double& mel_energy : mel_log_energies) {
        mel_energy =
            std::max(-80.0, 10.0 * std::log10(std::max(1e-10, mel_energy) / max_mel_energy));
    }

    // DCT-II 取前 20 个系数；c=0 用 sqrt(1/40)，其余用 sqrt(2/40) 归一
    const int mfcc_coefficient_count = 20;
    const double dct_norm_scale = std::sqrt(2.0 / mfcc_mel_count);
    std::vector<double> mfcc_matrix(
        static_cast<size_t>(mfcc_coefficient_count) * frame_count, 0.0);
    for (int mfcc_index = 0; mfcc_index < mfcc_coefficient_count; ++mfcc_index) {
        const double dct_norm =
            (mfcc_index == 0) ? std::sqrt(1.0 / mfcc_mel_count) : dct_norm_scale;
        for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
            double dct_sum = 0.0;
            for (int mel_index = 0; mel_index < mfcc_mel_count; ++mel_index) {
                dct_sum += mel_log_energies[static_cast<size_t>(mel_index) * frame_count +
                                            frame_index] *
                           std::cos(M_PI * mfcc_index * (mel_index + 0.5) / mfcc_mel_count);
            }
            mfcc_matrix[static_cast<size_t>(mfcc_index) * frame_count + frame_index] =
                dct_norm * dct_sum;
        }
    }
    // delta 与 delta2（时间方向的一阶/二阶差分）
    const std::vector<double> delta_matrix =
        compute_delta(mfcc_matrix, mfcc_coefficient_count, frame_count);
    const std::vector<double> delta2_matrix =
        compute_delta(delta_matrix, mfcc_coefficient_count, frame_count);
    // 取第 row_index 行为独立 vector 的便捷 lambda（行主序切片）
    auto extract_row = [&](const std::vector<double>& matrix, int row_index) {
        return std::vector<double>(
            matrix.begin() + static_cast<long>(row_index) * frame_count,
            matrix.begin() + static_cast<long>(row_index + 1) * frame_count);
    };
    for (int mfcc_index = 0; mfcc_index < mfcc_coefficient_count; ++mfcc_index) {
        const std::string index_suffix = std::to_string(mfcc_index);
        const std::vector<double> mfcc_row = extract_row(mfcc_matrix, mfcc_index);
        const std::vector<double> delta_row = extract_row(delta_matrix, mfcc_index);
        const std::vector<double> delta2_row = extract_row(delta2_matrix, mfcc_index);
        feature_map["mfcc_mean_" + index_suffix] = mean_of(mfcc_row);
        feature_map["mfcc_std_" + index_suffix] = std_dev(mfcc_row);
        feature_map["mfcc_max_" + index_suffix] =
            mfcc_row.empty() ? 0.0
                             : *std::max_element(mfcc_row.begin(), mfcc_row.end());
        feature_map["mfcc_min_" + index_suffix] =
            mfcc_row.empty() ? 0.0
                             : *std::min_element(mfcc_row.begin(), mfcc_row.end());
        feature_map["mfcc_delta_mean_" + index_suffix] = mean_of(delta_row);
        feature_map["mfcc_delta_std_" + index_suffix] = std_dev(delta_row);
        feature_map["mfcc_delta2_mean_" + index_suffix] = mean_of(delta2_row);
        feature_map["mfcc_delta2_std_" + index_suffix] = std_dev(delta2_row);
    }

    // ---------------- 5. F0 基频轮廓（基于裁剪后信号） ----------------
    const std::vector<double> f0_contour =
        estimate_yin_pitch(trimmed_samples.data(), trimmed_samples.size(), sample_rate);
    // 只保留猫叫合理基频段 160~1950 Hz
    std::vector<double> valid_f0_values;
    for (double f0_hz : f0_contour) {
        if (f0_hz >= 160.0 && f0_hz <= 1950.0) valid_f0_values.push_back(f0_hz);
    }
    if (valid_f0_values.size() > 3) {
        const double f0_lowest_hz =
            *std::min_element(valid_f0_values.begin(), valid_f0_values.end());
        const double f0_highest_hz =
            *std::max_element(valid_f0_values.begin(), valid_f0_values.end());
        feature_map["f0_mean"] = mean_of(valid_f0_values);
        feature_map["f0_std"] = std_dev(valid_f0_values);
        feature_map["f0_min"] = f0_lowest_hz;
        feature_map["f0_max"] = f0_highest_hz;
        feature_map["f0_range"] = f0_highest_hz - f0_lowest_hz;
        feature_map["f0_voiced_ratio"] =
            static_cast<double>(valid_f0_values.size()) /
            std::max<size_t>(1, f0_contour.size());
        feature_map["f0_slope"] = linear_slope(valid_f0_values);
    } else {
        // 帧太少不可靠，全部置 0（训练时同规则，模型已适应）
        feature_map["f0_mean"] = 0.0;
        feature_map["f0_std"] = 0.0;
        feature_map["f0_min"] = 0.0;
        feature_map["f0_max"] = 0.0;
        feature_map["f0_range"] = 0.0;
        feature_map["f0_voiced_ratio"] = 0.0;
        feature_map["f0_slope"] = 0.0;
    }

    // ---------------- 6. Chroma 12 音级 ----------------
    // 每帧把 65~2000 Hz 的能量按最近 MIDI 音级（mod 12）累加，逐帧归一化。
    std::vector<double> chroma_matrix(static_cast<size_t>(12) * frame_count, 0.0);
    for (int frame_index = 0; frame_index < frame_count; ++frame_index) {
        double frame_chroma_sum = 0.0;
        for (int bin_index = 1; bin_index < bin_count; ++bin_index) {
            const double frequency_hz = bin_frequencies[bin_index];
            if (frequency_hz >= 65.0 && frequency_hz <= 2000.0) {
                const double midi_note = 69.0 + 12.0 * std::log2(frequency_hz / 440.0);
                const int pitch_class =
                    ((static_cast<int>(std::lround(midi_note)) % 12) + 12) % 12;
                chroma_matrix[static_cast<size_t>(pitch_class) * frame_count + frame_index] +=
                    power_spectrogram[bin_index][frame_index];
            }
        }
        for (int pitch_class = 0; pitch_class < 12; ++pitch_class) {
            frame_chroma_sum +=
                chroma_matrix[static_cast<size_t>(pitch_class) * frame_count + frame_index];
        }
        if (frame_chroma_sum > 1e-12) {
            for (int pitch_class = 0; pitch_class < 12; ++pitch_class) {
                chroma_matrix[static_cast<size_t>(pitch_class) * frame_count + frame_index] /=
                    frame_chroma_sum;
            }
        }
    }
    for (int pitch_class = 0; pitch_class < 12; ++pitch_class) {
        const std::vector<double> chroma_row = extract_row(chroma_matrix, pitch_class);
        feature_map["chroma_mean_" + std::to_string(pitch_class)] = mean_of(chroma_row);
        feature_map["chroma_std_" + std::to_string(pitch_class)] = std_dev(chroma_row);
    }

    // ---------------- 7. 去噪后信号的生物声学动态 ----------------
    // 更细的帧（256/128）找能量峰位置与衰减斜率
    const std::vector<double> clean_frame_rms =
        compute_rms_frames(cleaned_samples.data(), cleaned_samples.size(), 256, 128);
    size_t energy_peak_frame = 0;
    double energy_peak_rms = -1.0;
    for (size_t frame_index = 0; frame_index < clean_frame_rms.size(); ++frame_index) {
        if (clean_frame_rms[frame_index] > energy_peak_rms) {
            energy_peak_rms = clean_frame_rms[frame_index];
            energy_peak_frame = frame_index;
        }
    }
    feature_map["rms_peak_pos"] =
        static_cast<double>(energy_peak_frame) / std::max<size_t>(1, clean_frame_rms.size());
    // 峰值之后的能量衰减斜率（急促短叫 vs 拖长渐弱）
    if (energy_peak_frame + 2 < clean_frame_rms.size()) {
        feature_map["rms_decay_slope"] = linear_slope(std::vector<double>(
            clean_frame_rms.begin() + static_cast<long>(energy_peak_frame),
            clean_frame_rms.end()));
    } else {
        feature_map["rms_decay_slope"] = 0.0;
    }

    // 更细的 STFT（512/128）算谱通量与 25%/50% 低滚降点
    std::vector<std::vector<double>> clean_power_spectrogram;
    stft_power_spectrogram(cleaned_samples.data(), cleaned_samples.size(), 512, 128,
                           /*center=*/true, clean_power_spectrogram);
    const int clean_frame_count = static_cast<int>(clean_power_spectrogram[0].size());
    const int clean_bin_count = static_cast<int>(clean_power_spectrogram.size());
    std::vector<double> clean_bin_frequencies(clean_bin_count);
    for (int bin_index = 0; bin_index < clean_bin_count; ++bin_index) {
        clean_bin_frequencies[bin_index] =
            bin_index * (sample_rate / 2.0) / (clean_bin_count - 1);
    }

    std::vector<double> spectral_flux(clean_frame_count, 0.0);
    std::vector<double> rolloff25_per_frame(clean_frame_count, 0.0);
    std::vector<double> rolloff50_per_frame(clean_frame_count, 0.0);
    for (int frame_index = 0; frame_index < clean_frame_count; ++frame_index) {
        double frame_total_energy = 0.0;
        double positive_flux_sum = 0.0;
        for (int bin_index = 0; bin_index < clean_bin_count; ++bin_index) {
            const double power =
                clean_power_spectrogram[bin_index][frame_index] + 1e-12;
            frame_total_energy += power;
            if (frame_index > 0) {
                // 谱通量：相邻帧幅度谱的正增量之和（起音强度）
                const double magnitude_increase =
                    std::sqrt(clean_power_spectrogram[bin_index][frame_index]) -
                    std::sqrt(clean_power_spectrogram[bin_index][frame_index - 1]);
                if (magnitude_increase > 0) positive_flux_sum += magnitude_increase;
            }
        }
        spectral_flux[frame_index] = positive_flux_sum / clean_bin_count;
        double cumulative_energy = 0.0;
        double rolloff25_hz = clean_bin_frequencies.back();
        double rolloff50_hz = clean_bin_frequencies.back();
        bool rolloff25_found = false;
        bool rolloff50_found = false;
        for (int bin_index = 0; bin_index < clean_bin_count; ++bin_index) {
            cumulative_energy += clean_power_spectrogram[bin_index][frame_index] + 1e-12;
            if (!rolloff25_found && cumulative_energy >= 0.25 * frame_total_energy) {
                rolloff25_hz = clean_bin_frequencies[bin_index];
                rolloff25_found = true;
            }
            if (!rolloff50_found && cumulative_energy >= 0.50 * frame_total_energy) {
                rolloff50_hz = clean_bin_frequencies[bin_index];
                rolloff50_found = true;
            }
        }
        rolloff25_per_frame[frame_index] = rolloff25_hz;
        rolloff50_per_frame[frame_index] = rolloff50_hz;
    }
    feature_map["flux_mean"] = mean_of(spectral_flux);
    feature_map["flux_std"] = std_dev(spectral_flux);
    feature_map["flux_max"] =
        spectral_flux.empty()
            ? 0.0
            : *std::max_element(spectral_flux.begin(), spectral_flux.end());

    feature_map["rolloff_25_mean"] = mean_of(rolloff25_per_frame);
    feature_map["rolloff_25_std"] = std_dev(rolloff25_per_frame);
    feature_map["rolloff_50_mean"] = mean_of(rolloff50_per_frame);
    feature_map["rolloff_50_std"] = std_dev(rolloff50_per_frame);

    // 去噪信号上的精细 F0 统计（中位数 / 四分位距 / 曲率 / 抖动）
    const std::vector<double> clean_f0_contour =
        estimate_yin_pitch(cleaned_samples.data(), cleaned_samples.size(), sample_rate);
    std::vector<double> valid_clean_f0_values;
    for (double f0_hz : clean_f0_contour) {
        if (f0_hz >= 160.0 && f0_hz <= 1950.0) valid_clean_f0_values.push_back(f0_hz);
    }
    if (valid_clean_f0_values.size() > 4) {
        std::vector<double> sorted_f0 = valid_clean_f0_values;
        std::sort(sorted_f0.begin(), sorted_f0.end());
        feature_map["f0_median"] = percentile(sorted_f0, 50.0);
        feature_map["f0_iqr"] = percentile(sorted_f0, 75.0) - percentile(sorted_f0, 25.0);
        feature_map["f0_curvature"] = quadratic_curvature(valid_clean_f0_values);
        // 抖动 jitter：相邻帧基频平均绝对变化 / 平均基频
        double abs_diff_sum = 0.0;
        for (size_t frame_rank = 1; frame_rank < valid_clean_f0_values.size(); ++frame_rank) {
            abs_diff_sum += std::abs(valid_clean_f0_values[frame_rank] -
                                     valid_clean_f0_values[frame_rank - 1]);
        }
        const double mean_abs_diff =
            abs_diff_sum / static_cast<double>(valid_clean_f0_values.size() - 1);
        feature_map["f0_jitter"] = mean_abs_diff / (mean_of(valid_clean_f0_values) + 1e-6);
    } else {
        feature_map["f0_median"] = 0.0;
        feature_map["f0_iqr"] = 0.0;
        feature_map["f0_curvature"] = 0.0;
        feature_map["f0_jitter"] = 0.0;
    }

    return feature_map;
}

}  // namespace dsp
}  // namespace zhimiao
