# zhimiao/harmony/entry/src/main/cpp/CMakeLists.txt
#
# 鸿蒙端 C++ 构建入口：核心库（仓库 core/，相对路径引用，单一代码源）
# + NAPI 桥接层（仓库 bindings/ohos/）编译为 libzhimiao.so。
# ArkTS 侧通过 import zhimiao from 'libzhimiao.so' 使用。
cmake_minimum_required(VERSION 3.16)
project(zhimiao_ohos CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 目录层级：cpp -> main -> src -> entry -> harmony -> zhimiao（仓库根）
get_filename_component(ZHIMIAO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)

add_library(zhimiao SHARED
    ${ZHIMIAO_ROOT}/core/src/json.cpp
    ${ZHIMIAO_ROOT}/core/src/wav.cpp
    ${ZHIMIAO_ROOT}/core/src/dsp.cpp
    ${ZHIMIAO_ROOT}/core/src/engine.cpp
    ${ZHIMIAO_ROOT}/core/src/api.cpp
    ${ZHIMIAO_ROOT}/bindings/ohos/napi_zhimiao.cpp
)
target_include_directories(zhimiao PRIVATE
    ${ZHIMIAO_ROOT}/core/include
)
# OHOS NAPI 运行时库（DevEco 工具链自带）
find_library(ace_napi_lib ace_napi.z REQUIRED)
target_link_libraries(zhimiao PUBLIC ${ace_napi_lib})
