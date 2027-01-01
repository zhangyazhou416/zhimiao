#!/usr/bin/env bash
# zhimiao/scripts/sync_model_to_harmony.sh
#
# 把重训模型与演示样本同步进鸿蒙工程的 rawfile（重新训练后需要重新执行）。
set -euo pipefail
cd "$(dirname "$0")/.."

RAWFILE_DIR="harmony/entry/src/main/resources/rawfile"
mkdir -p "$RAWFILE_DIR"

cp assets/models/cat_ai_model.json "$RAWFILE_DIR/cat_ai_model.json"
cp assets/samples/F_MIN01_EU_FN_BEN01_102.wav "$RAWFILE_DIR/demo_food.wav"
cp assets/samples/B_BRA01_MC_MN_SIM01_301.wav "$RAWFILE_DIR/demo_brushing.wav"
cp assets/samples/I_MIN01_EU_FN_BEN01_106.wav "$RAWFILE_DIR/demo_isolation.wav"

echo "已同步: rawfile/ {cat_ai_model.json, demo_food.wav, demo_brushing.wav, demo_isolation.wav}"
