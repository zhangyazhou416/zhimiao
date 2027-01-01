# 知喵（zhimiao）· 人猫声学互译核心

跨端猫语翻译 App 的**共享核心库**：一份 C++17 代码，服务安卓 / iOS / 鸿蒙
三端；UI 层规划用 Flutter（单代码库）+ 各端薄桥接层。

> 猫叫声没有人类语言那样的词汇与语法。本项目做的是
> **声学特征 → 情绪/意图**的经验推断，结果仅供娱乐与参考。

## 当前状态

- [x] C++ 核心库：DSP 特征管线 + 双分支推理引擎 + C ABI（三端绑定唯一入口）
- [x] 与 Meow 原版语义交叉验证：独立 Python 参考实现对比，
      234 维特征最大相对差 ≤ 1e-6，融合概率差 ≤ 2.6e-5
- [x] 回归测试 16/16 通过（`bash scripts/build_windows.sh && ./build/zhimiao_tests.exe assets`）
- [ ] 三端桥接落地（JNI / NAPI / FFI 骨架已就位）
- [ ] 自有训练管线重训模型（根治下方已知问题）

## 目录结构

```
zhimiao/
├── core/
│   ├── include/zhimiao/     # 公开头文件
│   │   ├── api.h            # C ABI（三端绑定的唯一入口，纯 C 类型/错误码）
│   │   ├── engine.h         # ZmEngine 推理引擎
│   │   ├── dsp.h            # DSP 特征管线
│   │   ├── wav.h            # WAV 解码
│   │   └── json.h           # 极简 JSON 解析（无第三方依赖）
│   ├── src/                 # 对应实现（全部中文注释、snake_case 命名）
│   └── tests/test_pipeline.cpp  # 端到端回归测试
├── bindings/
│   ├── android/             # JNI 骨架 + NDK CMake + Kotlin 包装类
│   ├── ohos/                # NAPI 骨架（鸿蒙 NEXT）
│   └── flutter/             # dart:ffi 接入计划
├── tools/
│   ├── zhimiao_cli.cpp      # 命令行验证工具（wav 批量分析）
│   ├── feature_debug.cpp    # 特征 z-score 体检 / --json-features 全量导出
│   └── reference/kt_reference.py  # Kotlin→Python 独立参考实现（交叉验证用）
├── assets/
│   ├── models/cat_ai_model.json  # 权重（346KB，来自 Meow 项目，MIT）
│   └── samples/             # CatMeows 数据集 3 个标注样本（B/F/I）
├── scripts/build_windows.sh # Windows(MSYS2 g++) 一键构建+测试
└── CMakeLists.txt           # 桌面/NDK/OHOS 通用构建配置
```

## 架构（为什么核心是 C++）

```
┌──────────── UI 层（Flutter 单代码库，规划）────────────┐
└───── dart:ffi ──────────────┬────────────────────────┘
                              ▼
┌──────────── C ABI（api.h，纯 C 类型、错误码）──────────┐
├──────────── C++17 核心（一份代码）────────────────────┤
│ WAV/PCM → 重采样8k → 去噪 → 234维特征 → LogisticReg    │
│                       → 128x32 Mel谱 → 2D CNN          │
│ 融合 = 0.45×声学 + 0.55×CNN  →  类别 B撒娇/F讨食/I孤独  │
└──────┬──────────────┬───────────────┬─────────────────┘
   安卓: JNI/NDK   iOS: C桥接      鸿蒙: NAPI(ArkTS)
```

推理不用 TFLite/ONNX：模型仅 346KB，直接手写 C++ 前向推理，
三端行为完全一致、零框架依赖。

## 快速开始（桌面验证）

```bash
bash scripts/build_windows.sh          # MSYS2/MinGW；Linux/macOS 也可用 CMakeLists.txt
./build/zhimiao_tests.exe assets       # 回归测试
./build/zhimiao_cli.exe assets/models/cat_ai_model.json assets/samples/*.wav
```

## 已知问题（如实记录）

**上游模型质量局限**：Meow 项目只发布了 Kotlin 运行时与权重，未发布训练
脚本 features.py。交叉验证发现其运行时特征与训练分布存在系统性漂移——
`flux_mean` 约低 30 倍（训练均值 0.618±0.147 vs 运行时 0.01~0.05）、
`contrast_mean_1`、`rolloff95_mean` 显著偏低——导致声学分支对本组官方样本
输出压倒性的 I 类（孤独），压制 CNN 分支的正确判断；Isolation 样本 top-1
正确，Food/Brushing 样本 top-1 偏移（F 概率仍显著高于 B）。

**根治路径**：用工作区 `cat-meow-translator/cat-alan/` 的训练代码 +
CatMeows 数据集重训模型，训练与运行时特征管线同源（导出同一 JSON
权重格式），从机制上消除漂移。

## 协议与致谢

- 本仓库代码：MIT License
- `assets/models/cat_ai_model.json` 与 DSP 算法逻辑：
  来自 [MParsa9011/Meow](https://github.com/MParsa9011/Meow)（MIT），
  Copyright © 2026 Mohammad Parsa Salehi
- `assets/samples/*.wav`：CatMeows 公开数据集（经 Meow 打包）
- 命名规范：函数/变量 snake_case；每完成一个功能做一次
  `[add]/[update]/[fix]` 格式的 git 提交
