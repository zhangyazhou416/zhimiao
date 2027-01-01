# zhimiao/CMakeLists.txt
#
# 核心库构建配置。同一份 CMake 同时服务三类构建目标：
#   - 桌面验证（本文件直接使用：MSYS2/MinGW、Linux、macOS）
#   - Android NDK（用 -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake 交叉编译）
#   - HarmonyOS（用 DevEco 的 OHOS 工具链文件交叉编译）
# iOS 走 Xcode 生成器或 ios.toolchain.cmake，产出静态库后再打 xcframework。
cmake_minimum_required(VERSION 3.16)
project(zhimiao_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------- 核心静态库
add_library(zhimiao_core STATIC
    core/src/json.cpp
    core/src/wav.cpp
    core/src/dsp.cpp
    core/src/engine.cpp
    core/src/api.cpp
)
target_include_directories(zhimiao_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/core/include)

# Windows 上静态库自动导出/导入不需要，纯静态使用
if(MSVC)
    target_compile_options(zhimiao_core PRIVATE /W4 /utf-8)
else()
    target_compile_options(zhimiao_core PRIVATE -Wall -Wextra)
endif()

# ---------------------------------------------------------------- 命令行工具
add_executable(zhimiao_cli tools/zhimiao_cli.cpp)
target_link_libraries(zhimiao_cli PRIVATE zhimiao_core)

# ---------------------------------------------------------------- 测试
enable_testing()
add_executable(zhimiao_tests core/tests/test_pipeline.cpp)
target_link_libraries(zhimiao_tests PRIVATE zhimiao_core)
add_test(NAME pipeline_tests COMMAND zhimiao_tests ${CMAKE_CURRENT_SOURCE_DIR}/assets)
