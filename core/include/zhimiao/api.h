// zhimiao/core/include/zhimiao/api.h
//
// 对外的 C 语言稳定接口（ABI），是三端绑定的唯一入口：
//   - Android (JNI/NDK)：JNI 层调本头文件
//   - iOS：Swift 通过 C 桥接头直接调用
//   - HarmonyOS (ArkTS)：NAPI 层调本头文件
// 设计原则：所有跨边界类型都是 POD/C 标准类型，不抛异常，
// 错误用返回码表达（0 = 成功，负数 = 失败），不暴露 C++ 对象。
//
// 一次使用的典型流程：
//   1. 读入 cat_ai_model.json 全文
//   2. zm_engine_create_from_json() 创建引擎（进程内保留，可复用）
//   3. 每段录音调用一次 zm_analyze_pcm()（内部自动重采样到 8kHz）
//   4. 退出前 zm_engine_destroy()
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZM_OK 0
#define ZM_ERR_NULL_ARGUMENT (-1)
#define ZM_ERR_BAD_MODEL (-2)
#define ZM_ERR_EMPTY_AUDIO (-3)
#define ZM_ERR_BAD_SAMPLE_RATE (-4)

// 引擎句柄（内部为 C++ 对象，外部不透明）。
// C++ 编译时直接别名到 zhimiao::ZmEngine，避免出现两个同名不完整类型；
// 纯 C 编译（其他语言 FFI）走不透明 struct 前置声明。
#ifdef __cplusplus
namespace zhimiao {
class ZmEngine;
}
typedef zhimiao::ZmEngine ZmEngine;
#else
typedef struct ZmEngine ZmEngine;
#endif

// 分析结果（POD，字段含义与 zhimiao/engine.h 的 ZmAnalysis 相同）
typedef struct ZmAnalysisResult {
    double probs[3];           // 三个类别的融合概率，顺序 0=B撒娇 1=F讨食 2=I孤独
    int32_t top_class;         // 最高概率类别下标
    double confidence;         // = probs[top_class]
    double pitch_hz;           // 基频中位数
    double raw_duration_sec;   // 原始时长
    double clean_duration_sec; // 去噪裁剪后时长
    double rms_energy;         // 帧 RMS 均值
    double peak_pos;           // 能量峰相对位置 0.0~1.0
    float waveform_bars[24];   // 波形条
} ZmAnalysisResult;

// 用模型 JSON 文本创建引擎；失败返回 NULL（error_message 可为 NULL）。
ZmEngine* zm_engine_create_from_json(const char* json_text, size_t json_length,
                                     const char** error_message);

// 释放引擎。
void zm_engine_destroy(ZmEngine* engine);

// 便捷接口：任意采样率的 16-bit 交错 PCM（单声道或多声道交错）。
// 内部先混音为单声道、线性重采样到 8 kHz，再走完整分析管线。
// sample_rate 必须为正；channel_count >= 1。
int zm_analyze_pcm(ZmEngine* engine, const int16_t* interleaved_pcm, int32_t sample_count,
                   int32_t channel_count, int32_t sample_rate, ZmAnalysisResult* result_out);

// 高级接口：已经是 8 kHz 单声道 float 的信号（App 录音管线常用）。
int zm_analyze_pcm_8k(ZmEngine* engine, const float* mono_pcm_8k, int32_t sample_count,
                      ZmAnalysisResult* result_out);

// 文件接口：完整 WAV 文件的内存字节（rawfile 演示样本 / 文件选择器均可用）。
// 内部解码、混音、重采样到 8 kHz 后走完整分析管线。
int zm_analyze_wav_bytes(ZmEngine* engine, const uint8_t* wav_bytes, int32_t byte_count,
                         ZmAnalysisResult* result_out);

// 类别下标 -> 英文标签（"brushing"/"food"/"isolation"），越界返回 "unknown"。
const char* zm_class_label(int32_t class_index);

// 类别下标 -> 中文标签（"撒娇抚摸"/"讨食"/"孤独不安"）。
const char* zm_class_label_zh(int32_t class_index);

// 核心库版本号（语义化版本 x10000 + y100 + z）
int zm_version(void);

#ifdef __cplusplus
}  // extern "C"
#endif
