// zhimiao/core/include/zhimiao/engine.h
//
// 猫叫意图分类引擎 —— Meow 项目 CatAiInferenceEngine.kt（MIT 协议，
// github.com/MParsa9011/Meow）的 1:1 C++ 移植。
//
// 混合后期融合（Hybrid Late Fusion）架构，与 Kotlin 原版完全一致：
//   分支 1（声学）：234 维声学特征 -> StandardScaler -> SelectKBest(200)
//                   -> 多分类逻辑回归；权重占比 w_acoustic（默认 0.45）
//   分支 2（CNN）  ：128x32 Mel 频谱图 -> Conv2D(1->16,k3,p1) -> BN+ReLU
//                   -> MaxPool2x2 -> Conv2D(16->32,k3,p1) -> BN+ReLU
//                   -> MaxPool2x2 -> Linear(8192->3)；权重占比 1-w_acoustic（0.55）
//   融合：final_prob = w_acoustic * 声学分支 + (1-w_acoustic) * CNN 分支
//
// 类别顺序（与训练一致，不可改动）：0 = B 撒娇/抚摸, 1 = F 讨食, 2 = I 孤独/不安。
// CNN 数值计算使用 float 累加（与 Kotlin FloatArray 一致），声学分支全程 double。
#pragma once

#include <string>
#include <vector>

namespace zhimiao {

// 一次完整分析的结果（供 UI 层展示的全部原始数据）
struct ZmAnalysis {
    double probs[3];           // 三个类别的融合概率，顺序 B/F/I
    int top_class;             // 最高概率的类别下标：0=B, 1=F, 2=I
    double confidence;         // = probs[top_class]
    double pitch_hz;           // YIN 基频中位数（有效范围 160~1950 Hz），无值时 450.0
    double raw_duration_sec;   // 原始音频时长
    double clean_duration_sec; // 去噪/裁剪后时长
    double rms_energy;         // 去噪信号的帧 RMS 均值
    double peak_pos;           // 能量峰出现的位置（0.0~1.0 相对进度）
    float waveform_bars[24];   // 波形条（UI 显示用）
};

class ZmEngine {
public:
    // 从 cat_ai_model.json 的文本内容加载权重。
    // 失败时返回 false，err 填充简短的错误说明。
    bool load_from_json_text(const std::string& json_text, std::string& err);

    // 对一段 8 kHz 单声道 PCM 做完整分析。
    // 注意：传入的是"原始"信号（不要预先去噪），去噪在内部完成，
    // 与 Kotlin 原版 analyzeAudio 的行为一致。
    // noise_filter=false 时只做静音裁剪（调试用途）。
    bool analyze(const float* pcm_8k, size_t sample_count, bool noise_filter, ZmAnalysis* out,
                 std::string& err) const;

private:
    // 声学分支：234 特征 -> 缩放 -> 特征选择 -> 逻辑回归 -> softmax
    void run_acoustic_pipeline(const float* samples, size_t sample_count,
                               double acoustic_probs[3]) const;
    // CNN 分支：Mel 谱 -> 两层卷积块 -> 全连接 -> softmax
    void run_spectrogram_cnn(const float* cleaned_samples, size_t sample_count,
                             double cnn_probs[3]) const;

    // ------- 权重（由 load_from_json_text 填充） -------
    double w_acoustic_ = 0.45;
    std::vector<std::string> feature_names_;   // 234 个特征键名
    std::vector<double> scaler_mean_;          // StandardScaler 均值
    std::vector<double> scaler_scale_;         // StandardScaler 标准差
    std::vector<int> selected_indices_;        // SelectKBest 选出的特征下标（200 个）
    std::vector<double> logreg_coef_;          // 逻辑回归系数，布局 [类别 * 200 + 特征]
    std::vector<double> logreg_intercept_;     // 逻辑回归截距，3 个
    std::vector<float> conv1_weight_, conv1_bias_;
    std::vector<float> bn1_weight_, bn1_bias_, bn1_running_mean_, bn1_running_var_;
    std::vector<float> conv2_weight_, conv2_bias_;
    std::vector<float> bn2_weight_, bn2_bias_, bn2_running_mean_, bn2_running_var_;
    std::vector<float> fc_weight_;             // 3 * 8192
    std::vector<float> fc_bias_;               // 3
};

}  // namespace zhimiao
