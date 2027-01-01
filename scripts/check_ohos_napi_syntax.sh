#!/usr/bin/env bash
# zhimiao/scripts/check_ohos_napi_syntax.sh
#
# 无 OpenHarmony SDK 环境下的 NAPI 桥接层语法/类型检查：
# 用 tools/ohos_mock/napi/native_api.h（覆盖所用 API 表面的 mock 头）
# 对 bindings/ohos/napi_zhimiao.cpp 做 -fsyntax-only 编译检查。
# 行为级验证仍需 DevEco Studio + 真机/模拟器。
set -euo pipefail
cd "$(dirname "$0")/.."

g++ -std=c++17 -fsyntax-only -Wall -Wextra \
    -Itools/ohos_mock \
    -Icore/include \
    bindings/ohos/napi_zhimiao.cpp

echo "OK: NAPI 桥接层语法检查通过"
