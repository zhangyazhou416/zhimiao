// zhimiao/bindings/ohos/napi_zhimiao.cpp
//
// HarmonyOS / OpenHarmony NEXT 的 NAPI 桥接层（完整实现）。
// ArkTS 侧用法（entry/src/main/ets/pages/Index.ets 有完整示例）：
//
//   import zhimiao from 'libzhimiao.so';
//
//   // 创建引擎：模型 JSON 文本或原始字节均可；返回 external 句柄，
//   // 由 JS 引擎 GC 自动释放（finalizer 调 zm_engine_destroy），无需手动销毁
//   const handle = zhimiao.createEngine(modelJsonText);
//   const result = zhimiao.analyzePcm(handle, int16PcmArray, sampleCount, 1, 8000);
//   const result2 = zhimiao.analyzeWavBytes(handle, wavByteArray);
//   const label = zhimiao.classLabelZh(result.topClass);
//
// 线程模型：引擎只读，analyzePcm/analyzeWavBytes 可在任意线程调用；
// napi_create_external 的 finalizer 由事件循环在 GC 时调用。
#include "napi/native_api.h"

#include <string>
#include <vector>

#include "zhimiao/api.h"

namespace {

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

// 取回调的第 index 个参数
bool get_argument(napi_env env, napi_callback_info info, size_t index, napi_value* out,
                  size_t* argc_out = nullptr) {
    size_t argc = index + 1;
    napi_value argv[8];
    if (napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr) != napi_ok) return false;
    if (argc_out) *argc_out = argc;
    if (argc <= index) return false;
    *out = argv[index];
    return true;
}

bool is_string(napi_env env, napi_value value) {
    napi_valuetype value_type = napi_undefined;
    if (napi_typeof(env, value, &value_type) != napi_ok) return false;
    return value_type == napi_string;
}

bool is_object(napi_env env, napi_value value) {
    napi_valuetype value_type = napi_undefined;
    if (napi_typeof(env, value, &value_type) != napi_ok) return false;
    return value_type == napi_object;
}

// 读取 string 参数到 std::string（两次调用：先取长度再取内容）
bool get_string_value(napi_env env, napi_value value, std::string& out) {
    size_t string_length = 0;
    if (napi_get_value_string_utf8(env, value, nullptr, 0, &string_length) != napi_ok) {
        return false;
    }
    out.resize(string_length);
    if (napi_get_value_string_utf8(env, value, out.data(), string_length + 1,
                                   &string_length) != napi_ok) {
        return false;
    }
    out.resize(string_length);
    return true;
}

// 读取二进制参数：支持 Int16Array/Uint8Array 等 TypedArray 与裸 ArrayBuffer。
// out 指向 JS 内存（调用期间有效，不需要复制）
bool get_binary_view(napi_env env, napi_value value, const uint8_t** bytes_out,
                     size_t* byte_count_out) {
    bool is_typed_array = false;
    bool is_array_buffer = false;
    if (napi_is_typedarray(env, value, &is_typed_array) != napi_ok) return false;
    if (napi_is_arraybuffer(env, value, &is_array_buffer) != napi_ok) return false;

    if (is_typed_array) {
        napi_typedarray_type array_type = napi_int8_array;
        size_t element_count = 0;
        void* element_data = nullptr;
        napi_value array_buffer;
        size_t byte_offset = 0;
        if (napi_get_typedarray_info(env, value, &array_type, &element_count, &element_data,
                                     &array_buffer, &byte_offset) != napi_ok) {
            return false;
        }
        size_t element_size = 1;
        if (array_type == napi_int16_array || array_type == napi_uint16_array) {
            element_size = 2;
        } else if (array_type == napi_int32_array || array_type == napi_uint32_array ||
                   array_type == napi_float32_array) {
            element_size = 4;
        }
        *bytes_out = static_cast<const uint8_t*>(element_data);
        *byte_count_out = element_count * element_size;
        return true;
    }
    if (is_array_buffer) {
        void* buffer_data = nullptr;
        size_t buffer_length = 0;
        if (napi_get_arraybuffer_info(env, value, &buffer_data, &buffer_length) != napi_ok) {
            return false;
        }
        *bytes_out = static_cast<const uint8_t*>(buffer_data);
        *byte_count_out = buffer_length;
        return true;
    }
    return false;
}

// 从 external 参数取引擎句柄
ZmEngine* get_engine_handle(napi_env env, napi_value value) {
    void* external_data = nullptr;
    if (napi_get_value_external(env, value, &external_data) != napi_ok) return nullptr;
    return static_cast<ZmEngine*>(external_data);
}

// 把 ZmAnalysisResult 组包成 JS 对象
napi_value make_result_object(napi_env env, const ZmAnalysisResult& result) {
    napi_value object;
    if (napi_create_object(env, &object) != napi_ok) return nullptr;

    napi_value probs_array;
    if (napi_create_array(env, &probs_array) != napi_ok) return nullptr;
    for (int class_index = 0; class_index < 3; ++class_index) {
        napi_value probability;
        napi_create_double(env, result.probs[class_index], &probability);
        napi_set_element(env, probs_array, class_index, probability);
    }
    napi_set_named_property(env, object, "probs", probs_array);

    napi_value top_class;
    napi_create_int32(env, result.top_class, &top_class);
    napi_set_named_property(env, object, "topClass", top_class);

    auto set_number = [&](const char* name, double value) {
        napi_value number_value;
        napi_create_double(env, value, &number_value);
        napi_set_named_property(env, object, name, number_value);
    };
    set_number("confidence", result.confidence);
    set_number("pitchHz", result.pitch_hz);
    set_number("rawDurationSec", result.raw_duration_sec);
    set_number("cleanDurationSec", result.clean_duration_sec);
    set_number("rmsEnergy", result.rms_energy);
    set_number("peakPos", result.peak_pos);

    napi_value bars_array;
    if (napi_create_array(env, &bars_array) != napi_ok) return nullptr;
    for (int bar_index = 0; bar_index < 24; ++bar_index) {
        napi_value bar_value;
        napi_create_double(env, static_cast<double>(result.waveform_bars[bar_index]),
                           &bar_value);
        napi_set_element(env, bars_array, bar_index, bar_value);
    }
    napi_set_named_property(env, object, "waveformBars", bars_array);
    return object;
}

// ---------------------------------------------------------------------------
// 导出的函数
// ---------------------------------------------------------------------------

// createEngine(model: string | Uint8Array): external
napi_value CreateEngine(napi_env env, napi_callback_info info) {
    napi_value model_argument;
    if (!get_argument(env, info, 0, &model_argument)) {
        napi_throw_error(env, nullptr, "createEngine 需要模型 JSON（string 或 Uint8Array）");
        return nullptr;
    }
    std::string model_text;
    if (is_string(env, model_argument)) {
        if (!get_string_value(env, model_argument, model_text)) {
            napi_throw_error(env, nullptr, "模型 JSON 字符串读取失败");
            return nullptr;
        }
    } else if (is_object(env, model_argument)) {
        const uint8_t* model_bytes = nullptr;
        size_t model_byte_count = 0;
        if (!get_binary_view(env, model_argument, &model_bytes, &model_byte_count)) {
            napi_throw_error(env, nullptr, "模型字节参数类型不支持");
            return nullptr;
        }
        model_text.assign(reinterpret_cast<const char*>(model_bytes), model_byte_count);
    } else {
        napi_throw_error(env, nullptr, "createEngine 需要 string 或 Uint8Array");
        return nullptr;
    }

    const char* model_error = nullptr;
    ZmEngine* engine = zm_engine_create_from_json(model_text.data(), model_text.size(),
                                                  &model_error);
    if (engine == nullptr) {
        napi_throw_error(env, nullptr, model_error ? model_error : "模型加载失败");
        return nullptr;
    }

    // external + finalizer：JS GC 回收该值时自动 zm_engine_destroy，杜绝泄漏/双重释放
    napi_value external_handle;
    if (napi_create_external(env, engine,
                             [](napi_env /*env*/, void* data, void* /*hint*/) {
                                 zm_engine_destroy(static_cast<ZmEngine*>(data));
                             },
                             nullptr, &external_handle) != napi_ok) {
        zm_engine_destroy(engine);
        napi_throw_error(env, nullptr, "创建引擎句柄失败");
        return nullptr;
    }
    return external_handle;
}

// analyzePcm(handle, pcm: Int16Array | ArrayBuffer, sampleCount, channelCount,
//            sampleRate): AnalysisResult
napi_value AnalyzePcm(napi_env env, napi_callback_info info) {
    napi_value handle_argument, pcm_argument, count_argument, channel_argument, rate_argument;
    if (!get_argument(env, info, 0, &handle_argument) ||
        !get_argument(env, info, 1, &pcm_argument) ||
        !get_argument(env, info, 2, &count_argument) ||
        !get_argument(env, info, 3, &channel_argument) ||
        !get_argument(env, info, 4, &rate_argument)) {
        napi_throw_error(env, nullptr, "analyzePcm(handle, pcm, sampleCount, channelCount, sampleRate)");
        return nullptr;
    }
    ZmEngine* engine = get_engine_handle(env, handle_argument);
    if (engine == nullptr) {
        napi_throw_error(env, nullptr, "引擎句柄无效");
        return nullptr;
    }

    double sample_count_double = 0.0, channel_count_double = 0.0, sample_rate_double = 0.0;
    if (napi_get_value_double(env, count_argument, &sample_count_double) != napi_ok ||
        napi_get_value_double(env, channel_argument, &channel_count_double) != napi_ok ||
        napi_get_value_double(env, rate_argument, &sample_rate_double) != napi_ok) {
        napi_throw_error(env, nullptr, "sampleCount/channelCount/sampleRate 必须是 number");
        return nullptr;
    }

    // PCM 支持 Int16Array 或裸 ArrayBuffer（按 int16 解释）
    const uint8_t* pcm_bytes = nullptr;
    size_t pcm_byte_count = 0;
    if (!get_binary_view(env, pcm_argument, &pcm_bytes, &pcm_byte_count)) {
        napi_throw_error(env, nullptr, "pcm 需要 Int16Array 或 ArrayBuffer");
        return nullptr;
    }
    if (pcm_byte_count % 2 != 0) {
        napi_throw_error(env, nullptr, "PCM 字节数必须是 2 的倍数（16bit）");
        return nullptr;
    }
    const int16_t* interleaved_pcm = reinterpret_cast<const int16_t*>(pcm_bytes);
    const size_t total_element_count = pcm_byte_count / 2;
    const int32_t requested_sample_count = static_cast<int32_t>(sample_count_double);
    // sampleCount 为 0/缺省时按全部元素分析
    const int32_t effective_sample_count =
        requested_sample_count > 0
            ? (requested_sample_count <= static_cast<int32_t>(total_element_count)
                   ? requested_sample_count
                   : static_cast<int32_t>(total_element_count))
            : static_cast<int32_t>(total_element_count);
    if (effective_sample_count <= 0) {
        napi_throw_error(env, nullptr, "PCM 为空");
        return nullptr;
    }

    ZmAnalysisResult result;
    const int status = zm_analyze_pcm(engine, interleaved_pcm, effective_sample_count,
                                      static_cast<int32_t>(channel_count_double),
                                      static_cast<int32_t>(sample_rate_double), &result);
    if (status != ZM_OK) {
        napi_throw_error(env, nullptr, "分析失败（错误码见 hilog）");
        return nullptr;
    }
    return make_result_object(env, result);
}

// analyzeWavBytes(handle, bytes: Uint8Array | ArrayBuffer): AnalysisResult
napi_value AnalyzeWavBytes(napi_env env, napi_callback_info info) {
    napi_value handle_argument, bytes_argument;
    if (!get_argument(env, info, 0, &handle_argument) ||
        !get_argument(env, info, 1, &bytes_argument)) {
        napi_throw_error(env, nullptr, "analyzeWavBytes(handle, bytes)");
        return nullptr;
    }
    ZmEngine* engine = get_engine_handle(env, handle_argument);
    if (engine == nullptr) {
        napi_throw_error(env, nullptr, "引擎句柄无效");
        return nullptr;
    }
    const uint8_t* wav_bytes = nullptr;
    size_t wav_byte_count = 0;
    if (!get_binary_view(env, bytes_argument, &wav_bytes, &wav_byte_count)) {
        napi_throw_error(env, nullptr, "bytes 需要 Uint8Array 或 ArrayBuffer");
        return nullptr;
    }
    ZmAnalysisResult result;
    const int status = zm_analyze_wav_bytes(engine, wav_bytes,
                                            static_cast<int32_t>(wav_byte_count), &result);
    if (status != ZM_OK) {
        napi_throw_error(env, nullptr, "WAV 分析失败");
        return nullptr;
    }
    return make_result_object(env, result);
}

// classLabelZh(classIndex: number): string
napi_value ClassLabelZh(napi_env env, napi_callback_info info) {
    napi_value index_argument;
    if (!get_argument(env, info, 0, &index_argument)) return nullptr;
    int32_t class_index = -1;
    if (napi_get_value_int32(env, index_argument, &class_index) != napi_ok) return nullptr;
    napi_value label_value;
    if (napi_create_string_utf8(env, zm_class_label_zh(class_index), NAPI_AUTO_LENGTH,
                                &label_value) != napi_ok) {
        return nullptr;
    }
    return label_value;
}

// classLabelEn(classIndex: number): string
napi_value ClassLabelEn(napi_env env, napi_callback_info info) {
    napi_value index_argument;
    if (!get_argument(env, info, 0, &index_argument)) return nullptr;
    int32_t class_index = -1;
    if (napi_get_value_int32(env, index_argument, &class_index) != napi_ok) return nullptr;
    napi_value label_value;
    if (napi_create_string_utf8(env, zm_class_label(class_index), NAPI_AUTO_LENGTH,
                                &label_value) != napi_ok) {
        return nullptr;
    }
    return label_value;
}

// version(): number
napi_value Version(napi_env env, napi_callback_info /*info*/) {
    napi_value version_value;
    napi_create_int32(env, zm_version(), &version_value);
    return version_value;
}

}  // namespace

// 模块注册：ArkTS 侧 import zhimiao from 'libzhimiao.so'
EXTERN_C_START
static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor properties[] = {
        {"createEngine", nullptr, CreateEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"analyzePcm", nullptr, AnalyzePcm, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"analyzeWavBytes", nullptr, AnalyzeWavBytes, nullptr, nullptr, nullptr, napi_default,
         nullptr},
        {"classLabelZh", nullptr, ClassLabelZh, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"classLabelEn", nullptr, ClassLabelEn, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"version", nullptr, Version, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(properties) / sizeof(properties[0]), properties);
    return exports;
}
EXTERN_C_END

static napi_module zhimiao_module = {
    .nm_version = 1,
    .nm_flags = 0,
    .nm_filename = nullptr,
    .nm_register_func = Init,
    .nm_modname = "zhimiao",
    .nm_priv = nullptr,
    .reserved = {0},
};

extern "C" __attribute__((constructor)) void RegisterZhimiaoModule(void) {
    napi_module_register(&zhimiao_module);
}
