# zhimiao/bindings/android/CMakeLists.txt
#
# Android NDK 构建脚本：把核心库 + JNI 桥接层编译为 libzhimiao_jni.so。
# 在 app/build.gradle.kts 中配置（Gradle 会用 AGP 内置 NDK 调本文件）：
#
#   android {
#       ...
#       externalNativeBuild {
#           cmake {
#               path = file("src/main/cpp/CMakeLists.txt")  // 把本文件与 jni 源码放到该路径
#               version = "3.22.1"
#           }
#       }
#       defaultConfig {
#           externalNativeBuild { cmake { arguments += listOf("-DANDROID_STL=c++_static") } }
#       }
#   }
#
# 包名约定（三端统一）：com.zhimiao.meow
cmake_minimum_required(VERSION 3.22)
project(zhimiao_android LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 核心库源码位于仓库 core/ 目录（相对本文件的层级按实际放置调整）
add_library(zhimiao_core STATIC
    ../../../core/src/json.cpp
    ../../../core/src/wav.cpp
    ../../../core/src/dsp.cpp
    ../../../core/src/engine.cpp
    ../../../core/src/api.cpp
)
target_include_directories(zhimiao_core PUBLIC ../../../core/include)

add_library(zhimiao_jni SHARED zhimiao_jni.cpp)
target_link_libraries(zhimiao_jni PRIVATE zhimiao_core android log)
