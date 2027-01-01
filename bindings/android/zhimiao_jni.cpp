// zhimiao/bindings/android/zhimiao_jni.cpp
//
// Android JNI 桥接层（骨架）：把 C ABI 包装成 Kotlin 可调用的 native 方法。
// Kotlin 侧对应类：com.zhimiao.meow.core.ZmEngine（见同目录 ZmEngine.kt）
//
// 线程模型：
//   - nativeCreate 用模型 JSON 字节数组创建引擎，返回句柄（long 存指针）
//   - nativeAnalyze 可在工作线程调用（引擎只读，天然线程安全）
//   - nativeDestroy 在界面销毁/ViewModel onCleared 时调用，防泄漏
//
// TODO(下一步)：接入 Gradle externalNativeBuild 后真机联调；
//               录音路径用 AudioRecord(16bit PCM) -> ByteArray 直接喂入。
#include <jni.h>
#include <string>
#include <vector>

#include "zhimiao/api.h"

namespace {

// JNI 字符串 -> std::string（UTF-8）
std::string to_std_string(JNIEnv* env, jbyteArray bytes) {
    const jsize length = env->GetArrayLength(bytes);
    std::string out(static_cast<size_t>(length), '\0');
    env->GetByteArrayRegion(bytes, 0, length, reinterpret_cast<jbyte*>(out.data()));
    return out;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_zhimiao_meow_core_ZmEngine_nativeCreate(JNIEnv* env, jclass /*clazz*/,
                                                 jbyteArray model_json) {
    const std::string json_text = to_std_string(env, model_json);
    const char* error_message = nullptr;
    ZmEngine* engine = zm_engine_create_from_json(json_text.data(), json_text.size(),
                                                  &error_message);
    return reinterpret_cast<jlong>(engine);  // 失败为 0，Kotlin 侧判空
}

extern "C" JNIEXPORT void JNICALL
Java_com_zhimiao_meow_core_ZmEngine_nativeDestroy(JNIEnv* /*env*/, jclass /*clazz*/,
                                                  jlong handle) {
    zm_engine_destroy(reinterpret_cast<ZmEngine*>(handle));
}

extern "C" JNIEXPORT jint JNICALL
Java_com_zhimiao_meow_core_ZmEngine_nativeAnalyzePcm(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jshortArray pcm, jint sample_count,
    jint channel_count, jint sample_rate, jdoubleArray result_out) {
    // result_out 布局（12 个 double）：
    //   [0..2] probs B/F/I, [3] top_class, [4] confidence, [5] pitch_hz,
    //   [6] raw_duration, [7] clean_duration, [8] rms_energy, [9] peak_pos
    //   （波形条不进 JNI——UI 波形直接用 Kotlin 画，或后续加独立方法）
    auto* engine = reinterpret_cast<ZmEngine*>(handle);
    if (engine == nullptr || pcm == nullptr || result_out == nullptr) return -1;
    const jsize pcm_length = env->GetArrayLength(pcm);
    std::vector<int16_t> host_pcm(static_cast<size_t>(sample_count > 0 ? sample_count : 0));
    if (sample_count > pcm_length) return -1;
    env->GetShortArrayRegion(pcm, 0, sample_count,
                             reinterpret_cast<jshort*>(host_pcm.data()));

    ZmAnalysisResult result;
    const int status = zm_analyze_pcm(engine, host_pcm.data(), sample_count, channel_count,
                                      sample_rate, &result);
    if (status != ZM_OK) return status;

    std::vector<double> host_result(10);
    host_result[0] = result.probs[0];
    host_result[1] = result.probs[1];
    host_result[2] = result.probs[2];
    host_result[3] = static_cast<double>(result.top_class);
    host_result[4] = result.confidence;
    host_result[5] = result.pitch_hz;
    host_result[6] = result.raw_duration_sec;
    host_result[7] = result.clean_duration_sec;
    host_result[8] = result.rms_energy;
    host_result[9] = result.peak_pos;
    env->SetDoubleArrayRegion(result_out, 0, static_cast<jsize>(host_result.size()),
                              host_result.data());
    return ZM_OK;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_zhimiao_meow_core_ZmEngine_nativeClassLabelZh(JNIEnv* env, jclass /*clazz*/,
                                                       jint class_index) {
    const char* label = zm_class_label_zh(class_index);
    return env->NewStringUTF(label);
}
