#!/usr/bin/env bash
# zhimiao/scripts/build_windows.sh
#
# Windows 快速构建脚本（MSYS2/MinGW g++，不走 CMake，编译+测试一条龙）。
# 产物：build/zhimiao_cli.exe、build/zhimiao_tests.exe
# 用法：在仓库根目录执行  bash scripts/build_windows.sh
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p build

SOURCES=(core/src/json.cpp core/src/wav.cpp core/src/dsp.cpp core/src/engine.cpp core/src/api.cpp)

echo "==> 编译核心库对象文件"
OBJECTS=()
for source in "${SOURCES[@]}"; do
    object="build/$(basename "${source%.cpp}").o"
    g++ -std=c++17 -O2 -Wall -Wextra -Icore/include -c "$source" -o "$object"
    OBJECTS+=("$object")
done

echo "==> 链接 CLI 工具"
g++ -std=c++17 -O2 tools/zhimiao_cli.cpp "${OBJECTS[@]}" -Icore/include -o build/zhimiao_cli.exe

echo "==> 编译并链接回归测试"
g++ -std=c++17 -O2 core/tests/test_pipeline.cpp "${OBJECTS[@]}" -Icore/include -o build/zhimiao_tests.exe

echo "==> 编译特征调试工具"
g++ -std=c++17 -O2 tools/feature_debug.cpp "${OBJECTS[@]}" -Icore/include -o build/feature_debug.exe

echo "==> 构建完成: build/zhimiao_cli.exe, build/zhimiao_tests.exe, build/feature_debug.exe"
