// zhimiao/tools/ohos_mock/napi/native_api.h
//
// NAPI 头文件的桌面 mock：仅覆盖 bindings/ohos/napi_zhimiao.cpp 用到的 API 表面。
// 用途：在没有 OpenHarmony SDK 的开发机上做语法/类型级检查
// （scripts/check_ohos_napi_syntax.sh）。所有函数为空实现，不做运行时验证；
// 真正的行为验证必须用 DevEco Studio 构建 + 真机/模拟器运行。
//
// 与真实 SDK 的差异：真实头文件由 OpenHarmony 的 node-api 提供，签名一致。
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
#define EXTERN_C_START extern "C" {
#define EXTERN_C_END }
#else
#define EXTERN_C_START
#define EXTERN_C_END
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef const struct napi_env__* napi_env;
typedef const struct napi_value__* napi_value;
typedef struct napi_callback_info__* napi_callback_info;
typedef void* napi_ref;

typedef enum {
    napi_ok = 0,
    napi_invalid_arg = 1,
    napi_object_expected = 2,
    napi_string_expected = 3,
    napi_number_expected = 4,
    napi_boolean_expected = 5,
    napi_generic_failure = 6,
    napi_pending_exception = 7,
    napi_cancelled = 8
} napi_status;

typedef enum {
    napi_undefined = 0,
    napi_null = 1,
    napi_boolean = 2,
    napi_number = 3,
    napi_string = 4,
    napi_symbol = 5,
    napi_object = 6,
    napi_function = 7,
    napi_external = 8,
    napi_bigint = 9
} napi_valuetype;

typedef enum {
    napi_int8_array = 0,
    napi_uint8_array = 1,
    napi_uint8_clamped_array = 2,
    napi_int16_array = 3,
    napi_uint16_array = 4,
    napi_int32_array = 5,
    napi_uint32_array = 6,
    napi_float32_array = 7,
    napi_float64_array = 8,
    napi_bigint64_array = 9,
    napi_biguint64_array = 10
} napi_typedarray_type;

typedef enum { napi_default = 0, napi_writable = 1, napi_enumerable = 2 } napi_property_attributes;

// 函数指针类型（真实定义在 js_native_api_types.h，声明顺序需先于结构体）
typedef void (*napi_finalize)(napi_env env, void* finalize_data, void* finalize_hint);
typedef napi_value (*napi_callback)(napi_env env, napi_callback_info info);
typedef napi_value (*napi_addon_register_func)(napi_env env, napi_value exports);

typedef struct {
    const char* utf8name;
    napi_value name;
    napi_callback method;
    napi_callback getter;
    napi_callback setter;
    napi_value value;
    napi_property_attributes attributes;
    void* data;
} napi_property_descriptor;

typedef struct {
    int nm_version;
    uint32_t nm_flags;
    const char* nm_filename;
    napi_addon_register_func nm_register_func;
    const char* nm_modname;
    napi_finalize nm_priv;
    void* reserved[4];
} napi_module;

#define NAPI_AUTO_LENGTH static_cast<size_t>(-1)

inline napi_status napi_get_cb_info(napi_env env, napi_callback_info info, size_t* argc,
                                    napi_value* argv, napi_value* this_arg, void** data) {
    (void)env; (void)info; (void)argc; (void)argv; (void)this_arg; (void)data;
    return napi_ok;
}
inline napi_status napi_typeof(napi_env env, napi_value value, napi_valuetype* result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_is_typedarray(napi_env env, napi_value value, bool* result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_is_arraybuffer(napi_env env, napi_value value, bool* result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_get_typedarray_info(napi_env env, napi_value typedarray,
                                            napi_typedarray_type* type, size_t* length,
                                            void** data, napi_value* arraybuffer,
                                            size_t* byte_offset) {
    (void)env; (void)typedarray; (void)type; (void)length; (void)data;
    (void)arraybuffer; (void)byte_offset;
    return napi_ok;
}
inline napi_status napi_get_arraybuffer_info(napi_env env, napi_value arraybuffer, void** data,
                                             size_t* byte_length) {
    (void)env; (void)arraybuffer; (void)data; (void)byte_length;
    return napi_ok;
}
inline napi_status napi_get_value_string_utf8(napi_env env, napi_value value, char* buffer,
                                              size_t buffer_size, size_t* result) {
    (void)env; (void)value; (void)buffer; (void)buffer_size; (void)result;
    return napi_ok;
}
inline napi_status napi_get_value_external(napi_env env, napi_value value, void** result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_get_value_double(napi_env env, napi_value value, double* result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_get_value_int32(napi_env env, napi_value value, int32_t* result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_create_object(napi_env env, napi_value* result) {
    (void)env; (void)result;
    return napi_ok;
}
inline napi_status napi_create_double(napi_env env, double value, napi_value* result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_create_int32(napi_env env, int32_t value, napi_value* result) {
    (void)env; (void)value; (void)result;
    return napi_ok;
}
inline napi_status napi_create_array(napi_env env, napi_value* result) {
    (void)env; (void)result;
    return napi_ok;
}
inline napi_status napi_set_element(napi_env env, napi_value object, uint32_t index,
                                    napi_value value) {
    (void)env; (void)object; (void)index; (void)value;
    return napi_ok;
}
inline napi_status napi_set_named_property(napi_env env, napi_value object, const char* name,
                                           napi_value value) {
    (void)env; (void)object; (void)name; (void)value;
    return napi_ok;
}
inline napi_status napi_create_external(napi_env env, void* data, napi_finalize finalize_cb,
                                        void* finalize_hint, napi_value* result) {
    (void)env; (void)data; (void)finalize_cb; (void)finalize_hint; (void)result;
    return napi_ok;
}
inline napi_status napi_create_string_utf8(napi_env env, const char* str, size_t length,
                                           napi_value* result) {
    (void)env; (void)str; (void)length; (void)result;
    return napi_ok;
}
inline napi_status napi_throw_error(napi_env env, const char* code, const char* message) {
    (void)env; (void)code; (void)message;
    return napi_ok;
}
inline napi_status napi_define_properties(napi_env env, napi_value object, size_t property_count,
                                          const napi_property_descriptor* properties) {
    (void)env; (void)object; (void)property_count; (void)properties;
    return napi_ok;
}
inline void napi_module_register(napi_module* module) { (void)module; }

#ifdef __cplusplus
}
#endif
