# 知喵 · 鸿蒙端（HarmonyOS NEXT）

完整的 DevEco Studio 工程：ArkTS UI（录音 + 结果卡片）→ NAPI（libzhimiao.so）
→ C++ 核心（仓库 `core/` 单一来源，本工程不复制核心代码）。

## 工程结构

```
harmony/
├── AppScope/                     # 应用级配置（bundleName: com.zhimiao.meow）
├── build-profile.json5           # 工程级构建配置
├── oh-package.json5 / hvigorfile.ts
└── entry/
    ├── build-profile.json5       # externalNativeOptions 指向 cpp/CMakeLists.txt
    └── src/main/
        ├── module.json5          # 页面注册 + 麦克风权限声明
        ├── cpp/CMakeLists.txt    # 相对路径引用仓库 core/ + bindings/ohos/
        ├── ets/
        │   ├── entryability/EntryAbility.ets
        │   ├── pages/Index.ets   # 人猫语音对话 UI（双向模式 + 对话气泡）
        │   └── services/         # 人猫互译规则 / 猫叫合成 / 语音识别 / 普通话播报
        └── resources/
            ├── base/element/     # 应用名、权限说明、启动背景色
            ├── base/media/       # 应用图标（scripts/make_ohos_icon.py 生成）
            ├── base/profile/main_pages.json
            └── rawfile/          # cat_ai_model.json + 3 个演示 wav（同步脚本维护）
```

## 构建（需要 DevEco Studio 5.x / API 12+）

1. 用 DevEco Studio 打开 `harmony/` 目录（File → Open）
2. 等待 `ohpm install` 与 hvigor sync 完成；若工程模板字段与 IDE 版本
   不匹配，用 IDE 新建空工程后对照搬入本目录的文件即可（字段见各 json5 注释）
3. 连接真机（或模拟器），Run 'entry'
4. 首次录音会弹出麦克风权限申请；不授予权限也可以先点演示样本体验

## 代码链路

```
Index.ets ──AudioCapturer(8k/16bit/单声道)──> Int16Array 合并
    │                                          │
    │ rawfile(cat_ai_model.json)              │
    ▼                                          ▼
zhimiao.createEngine(bytes)          zhimiao.analyzePcm(handle,...)
    │                                          │
    └──────── libzhimiao.so (NAPI) ────────────┘
                     │ zm_engine_create_from_json / zm_analyze_pcm
                     ▼
        仓库 core/（DSP 特征 + 双分支推理，与安卓/iOS 同一份代码）
```

## 重新训练模型后

```bash
bash scripts/sync_model_to_harmony.sh   # 把新权重与演示样本同步进 rawfile
```

## 已知边界

- NAPI 层在本机通过 mock 头做了语法/类型检查（`scripts/check_ohos_napi_syntax.sh`），
  行为验证需要 DevEco 真机/模拟器运行；如遇 NAPI 字段差异（API 版本变化），
  优先对照官方 node-api 文档调整 `bindings/ohos/napi_zhimiao.cpp`
- 录音期间未做实时波形预览（当前是"录完 → 一次性分析"），实时版需要
  readData 回调里节流刷新 @State，注意避免高频 UI 重绘
- 演示样本来自 CatMeows 数据集（CC-BY-NC-4.0），仅限非商用
