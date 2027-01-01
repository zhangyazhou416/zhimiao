// zhimiao/core/include/zhimiao/dsp.h
//
// 猫叫声数字信号处理（DSP）模块 —— Meow 项目 AudioDsp.kt（MIT 协议，
// github.com/MParsa9011/Meow）的 1:1 C++ 移植。
//
// 为什么必须"逐位对齐"移植：
//   下游 ZmEngine 加载的 cat_ai_model.json 权重，是在与下面这套 DSP 完全
//   相同的特征管线上训练出来的（234 维声学特征 + 128x32 Mel 谱）。
//   任何数值行为上的偏差（滤波器系数、归一化方式、帧长帧移、窗函数……）
//   都会直接拉低分类准确率。因此每个函数都保持与 Kotlin 原版相同的
//   计算顺序与数据类型（float/double 的取舍也一致）。
//
// 命名约定：函数与变量一律 snake_case；参数名力求自解释。
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace zhimiao {
namespace dsp {

// 目标采样率：整条特征管线统一在 8 kHz 单声道信号上进行。
// 猫叫基频范围约 160~1950 Hz，8 kHz 采样（奈奎斯特 4 kHz）完全够用。
constexpr int TARGET_SR = 8000;

// 目标样本数 = 2.0 秒 @ 8 kHz。
// CNN 分支要求固定长度的输入，不足补零、超出截断到这个长度。
constexpr int TARGET_SAMPLES = 16000;

// ---------------------------------------------------------------------------
// 预处理
// ---------------------------------------------------------------------------

// 线性插值重采样（与 Kotlin 原版一致的一阶插值，非理想带限重采样）。
// 用途：任意采样率（44.1k/48k 等）的录音统一降到 8 kHz。
std::vector<float> resample_linear(const float* input_samples, size_t sample_count,
                                   int source_rate, int target_rate);
std::vector<float> resample_linear(const std::vector<float>& input_samples, int source_rate,
                                   int target_rate);

// 标准去噪管线（对应训练脚本 features.py 的 denoise_audio，三步）：
//   1. 去直流（减去整段均值）
//   2. 70 Hz 二阶 Butterworth 高通（filtfilt 式：正向滤波 -> 序列反转 -> 再滤波 -> 反转回来，
//      实现零相位，消除滤波带来的相位失真）
//   3. 能量静音裁剪（top_db=25，低于峰值 25 dB 的帧视为静音）
// 若裁剪后剩余不足 0.25 秒，则退回"只滤波、不裁剪"的结果。
std::vector<float> denoise_audio(const float* samples, size_t sample_count,
                                 int sample_rate = TARGET_SR);
std::vector<float> denoise_audio(const std::vector<float>& samples, int sample_rate = TARGET_SR);

// 静音裁剪（独立于 denoise_audio 也可调用）。
// 以帧 RMS 的最大值为参照，阈值 = 最大值 * 10^(-top_db/20)；
// 保留从第一帧到最后一帧超过阈值的部分。
std::vector<float> trim_silence(const float* samples, size_t sample_count, double top_db = 25.0,
                                int frame_length = 512, int hop_length = 128);
std::vector<float> trim_silence(const std::vector<float>& samples, double top_db = 25.0,
                                int frame_length = 512, int hop_length = 128);

// ---------------------------------------------------------------------------
// 帧级特征
// ---------------------------------------------------------------------------

// 分帧 RMS（每帧能量）。返回长度 = max(1, 1 + (样本数 - frame_length) / hop_length)。
std::vector<double> compute_rms_frames(const float* samples, size_t sample_count, int frame_length,
                                       int hop_length);

// 分帧过零率（ZCR）：相邻样本符号翻转次数 / 帧长。用于区分气声/嘶叫与乐音。
std::vector<double> compute_zcr_frames(const float* samples, size_t sample_count, int frame_length,
                                       int hop_length);

// YIN 基频估计（猫叫搜索 150~2000 Hz，帧长 1024、帧移 256）。
// 返回每帧的基频（Hz），未检出为 0。实现为累计均值归一化差分（CMND）+
// 阈值 0.15 触发的局部最小值搜索；无命中时退化为全局最小值。
std::vector<double> estimate_yin_pitch(const float* samples, size_t sample_count,
                                       int sample_rate = TARGET_SR, double pitch_min_hz = 150.0,
                                       double pitch_max_hz = 2000.0, int frame_length = 1024,
                                       int hop_length = 256);

// ---------------------------------------------------------------------------
// CNN 分支输入
// ---------------------------------------------------------------------------

// 128 x 32 的 Mel 频谱图（CNN 分支的输入张量，行主序下标 mel_index*32 + frame_index）：
//   - 输入先补零/截断到 TARGET_SAMPLES（2 秒）
//   - STFT：n_fft=2048，hop=512，center=true（两端各补 n_fft/2 零）
//   - Slaney 公式 Mel 滤波器组 128 带
//   - 换算 dB（相对谱最大值，下限 -80 dB）后做 [0,1] min-max 归一化
std::vector<float> compute_mel_spectrogram_128x32(const float* cleaned_samples,
                                                  size_t sample_count,
                                                  int sample_rate = TARGET_SR);

// 波形条（给 UI 画实时波形用）：bar_count 个 RMS 归一化值，范围 [0.12, 1.0]。
std::vector<float> compute_waveform_bars(const float* samples, size_t sample_count,
                                         int bar_count = 24);

// ---------------------------------------------------------------------------
// 声学分支输入：234 维特征
// ---------------------------------------------------------------------------

// 提取 234 维声学特征，键名与 cat_ai_model.json 的 feature_names 一一对应
// （训练时就是用这些名字对齐特征的）。分组如下：
//   1. 时域/能量      duration, duration_ratio, rms_*, zcr_*            (8 维)
//   2. 频谱形状       cent_*, bw_*, rolloff85_*, rolloff95_*, flatness_* (12 维)
//   3. 谱对比度       contrast_{mean,std}_0..4                          (10 维)
//   4. MFCC(20)       每系数 mean/std/max/min + delta + delta2          (160 维)
//   5. F0 基频轮廓    f0_mean/std/min/max/range/voiced_ratio/slope       (7 维)
//   6. Chroma 12 类   chroma_{mean,std}_0..11                           (24 维)
//   7. 去噪后动态     rms_peak_pos, rms_decay_slope, flux_*, rolloff_25/50,
//                     f0_median/iqr/curvature/jitter                    (13 维)
// 缺键（例如音频太短提不出基频）时值置 0，引擎侧同样以 0 兜底——
// 与 Kotlin 原版行为一致。
std::unordered_map<std::string, double> extract234_features(const float* samples,
                                                            size_t sample_count,
                                                            int sample_rate = TARGET_SR);

}  // namespace dsp
}  // namespace zhimiao
