// zhimiao/bindings/ohos/napi_zhimiao.cpp
//
// HarmonyOS (OpenHarmony NEXT) NAPI 桥接层（骨架）：
// 把 C ABI 暴露为 ArkTS 模块 com.zhimiao.meow.core。
//
// 构建（DevEco Studio 工程内）：
//   entry/src/main/cpp/CMakeLists.txt 里 add_subdirectory 指向本文件所在目录，
//   产出 libzhimiao_napi.so；ArkTS 侧 import zhimiao from 'libzhimiao_napi.so'
//
// ArkTS 接口约定（与 Android 端语义一致，便于 UI 层复用逻辑）：
//   createEngine(jsonText: string): number            // 返回句柄，0 表示失败
//   analyzePcm(handle: number, pcm: ArrayBuffer, sampleCount: number,
//              channelCount: number, sampleRate: number): AnalysisResult
//   destroyEngine(handle: number): void
//   classLabelZh(classIndex: number): string
//
// TODO(下一步)：
//   1. 补 NAPI 实现细节（napi_create_external 引擎句柄生命周期管理）
//   2. ArkTS 录音插件：AudioCapturer(16bit) -> ArrayBuffer -> analyzePcm
#include "napi/native_api.h"
#include "zhimiao/api.h"

namespace {

// 句柄管理：把 ZmEngine* 包成 JS number 传回 ArkTS（骨架从简；
// 正式版建议 napi_external + finalizer 自动释放）
napi_value CreateEngine(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1];
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    // TODO: 取 JS string -> char* -> zm_engine_create_from_json -> 句柄
    (void)env;
    (void)argc;
    (void)argv;
    return nullptr;
}

napi_value AnalyzePcm(napi_env env, napi_callback_info info) {
    // TODO: 参数解包 -> zm_analyze_pcm -> 结果组包成 JS 对象
    (void)env;
    return nullptr;
}

napi_value ClassLabelZh(napi_env env, napi_callback_info info) {
    // TODO: class_index -> zm_class_label_zh -> napi_create_string_utf8
    (void)env;
    (void)info;
    return nullptr;
}

napi_value DestroyEngine(napi_env env, napi_callback_info info) {
    (void)env;
    (void)info;
    // TODO: zm_engine_destroy
    return nullptr;
}

}  // namespace

// 模块注册：ArkTS 侧 import zhimiao from 'libzhimiao_napi.so'
EXTERN_C_START
static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor properties[] = {
        {"createEngine", nullptr, CreateEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"analyzePcm", nullptr, AnalyzePcm, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"destroyEngine", nullptr, DestroyEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"classLabelZh", nullptr, ClassLabelZh, nullptr, nullptr, nullptr, napi_default, nullptr},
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
