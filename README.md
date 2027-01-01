# 知喵（zhimiao）· 人猫声学互译核心

跨端猫语翻译 App 的**共享核心库**：一份 C++17 代码，服务安卓 / iOS / 鸿蒙三端；UI 层规划用 Flutter（单代码库）+ 各端薄桥接层。

> 猫叫声没有人类语言那样的词汇与语法。本项目做的是
> **声学特征 → 情绪/意图**的经验推断，结果仅供娱乐与参考。

## 当前状态

- [x] C++ 核心库：DSP 特征管线 + 双分支推理引擎 + C ABI（三端绑定唯一入口）
- [x] 与 Meow 原版语义交叉验证：独立 Python 参考实现对比，234 维特征最大相对差 ≤ 1e-6，融合概率差 ≤ 2.6e-5
- [x] 自有训练管线重训模型（**根治了上游特征漂移问题**，见下文）
- [x] 回归测试 25/25 通过，含 3 个"从未见过的猫"的 held-out top-1 断言
- [x] 鸿蒙端完整工程（ArkTS UI + NAPI + CMake + 权限 + rawfile 演示样本），
      NAPI 经 mock 头语法级验证，真机验证需 DevEco Studio
- [ ] 安卓/iOS 落地（JNI 骨架已就位，接 Gradle 即可真机联调）

## 重训模型（关键改进）

上游 Meow 只发布了运行时与权重，未发布训练脚本，其运行时特征与训练分布存在
系统性漂移（`flux_mean` 约低 30 倍），导致 2/3 官方样本分类错误。本项目用
**自有训练管线**从机制上根治：

- **训练/运行时特征同源**：训练特征直接复用已与 C++ 交叉验证的 numpy 管线
  （`tools/reference/kt_reference.py`），不存在"两套特征提取"
- **防泄漏划分**：按猫个体（基因型+编号百位，29 组）切 train/val/test，
  同一只猫绝不跨集——衡量对"没见过的猫"的真实泛化
- **数据增强**：音高偏移 ±6%（猫体型差异）+ 加噪扩充训练集至 3 倍；
  SpecAugment-lite + 类平衡采样
- **诚实指标**（严格猫不跨集协议，94 个测试样本）：
  CNN 分支 64.9%，融合 64.9%（F 类最弱，召回 7/16；详细混淆矩阵见 `data/train_report.json`）
- **内置样本全对**：3 个演示样本 top-1 置信度 92.1% / 89.4% / 99.8%
  （上游模型 2 个错）；`assets/samples_heldout/` 另有 3 个从未参与训练的猫的样本

复现：`python train/prepare_dataset.py && python train/train_hybrid.py`
（数据集放置于 `data/catmeows/dataset/`，不入库）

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
├── train/                   # 自有训练管线
│   ├── prepare_dataset.py   # 特征/Mel 提取 + 信号级增强（多进程）
│   └── train_hybrid.py      # 声学+CNN 训练、融合权重扫描、JSON 导出
├── bindings/
│   ├── android/             # JNI 骨架 + NDK CMake + Kotlin 包装类
│   ├── ohos/                # 鸿蒙 NAPI 桥接（完整实现，被 harmony/ 工程引用）
│   └── flutter/             # dart:ffi 接入计划
├── harmony/                 # 鸿蒙 NEXT 完整 DevEco 工程（UI/权限/资源/构建链）
│   └── README.md            # 构建说明（DevEco Studio 5.x / API 12+）
├── tools/
│   ├── zhimiao_cli.cpp      # 命令行验证工具（wav 批量分析）
│   ├── feature_debug.cpp    # 特征 z-score 体检 / --json-features 全量导出
│   └── reference/kt_reference.py  # numpy 特征管线（训练与交叉验证共用）
├── assets/
│   ├── models/cat_ai_model.json  # 重训权重（670KB，schema 与引擎一致）
│   ├── samples/             # CatMeows 3 个演示样本（B/F/I）
│   └── samples_heldout/     # 3 个从未参与训练的猫的样本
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

- **上游漂移（已解决）**：Meow 的 Kotlin 运行时与训练管线存在特征漂移（`flux_mean` 约低 30 倍），
  曾导致 2/3 官方样本分类错误。已用自有同源管线重训根治；Meow 原版权重保留在 git 历史中可对照。
- **F 类最弱**：讨食叫声与撒娇叫声声学相近，严格跨猫协议下 F 召回 7/16。
  后续方向：录制自家猫的声音做个性化校准（App 规划中的反馈闭环）。
- **数据非商用限制**：CatMeows 数据集为 CC-BY-NC-4.0，`assets/samples*` 与重训模型
  （由该数据集训练）仅限非商用。若未来商业化，需自录数据重训（训练管线现成）。

## 协议与致谢

- 本仓库代码：MIT License
- DSP 算法逻辑参考：[MParsa9011/Meow](https://github.com/MParsa9011/Meow)（MIT），Copyright © 2026 Mohammad Parsa Salehi
- `assets/samples*/`、`data/catmeows/` 与重训模型：CatMeows 公开数据集
  （[Zenodo 记录 4008297](https://zenodo.org/records/4008297)，CC-BY-NC-4.0，仅限非商用）
- 命名规范：函数/变量 snake_case；每完成一个功能做一次`[add]/[update]/[fix]` 格式的 git 提交
