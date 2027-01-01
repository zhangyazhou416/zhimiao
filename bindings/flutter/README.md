# Flutter 绑定计划（dart:ffi）

Flutter 是三端 UI 的推荐方案（安卓/iOS 官方支持，鸿蒙走 OpenHarmony-SIG
的 flutter_flutter 移植版）。核心库经 `dart:ffi` 直调，无需消息通道。

## 接口草图

```dart
// lib/core/native_bindings.dart
import 'dart:ffi';
import 'dart:typed_data';

final DynamicLibrary _lib = DynamicLibrary.open('libzhimiao.so');

typedef _CreateFromJsonNative = Pointer<Void> Function(Pointer<Uint8>, IntPtr, Pointer<Pointer<Char>>);
typedef _CreateFromJson = Pointer<Void> Function(Pointer<Uint8>, int, Pointer<Pointer<Char>>);

class ZmNative {
  static final _createFromJson =
      _lib.lookupFunction<_CreateFromJsonNative, _CreateFromJson>('zm_engine_create_from_json');
  static final _analyzePcm =
      _lib.lookupFunction<...>('zm_analyze_pcm');       // 16-bit PCM 通用入口
  static final _analyzePcm8k =
      _lib.lookupFunction<...>('zm_analyze_pcm_8k');    // 8k float 入口
  static final _destroy = _lib.lookupFunction<...>('zm_engine_destroy');
  static final _classLabelZh = _lib.lookupFunction<...>('zm_class_label_zh');
}
```

结果结构体 `ZmAnalysisResult` 用 `dart:ffi` 的 `Struct` 镜像
`core/include/zhimiao/api.h` 里的 C 布局（probs[3] / top_class / ... / waveform_bars[24]）。

## 各平台动态库来源

| 平台 | so 产出方式 | 加载方式 |
|---|---|---|
| Android | Gradle externalNativeBuild + 本仓库 CMake | 随 APK 自动打包，`DynamicLibrary.open('libzhimiao.so')` |
| iOS | CMake 交叉编静态库 -> 打包 xcframework | 静态链接进 App，`DynamicLibrary.process()` |
| HarmonyOS | DevEco/OHOS 工具链编 libzhimiao.so 放进 har | `DynamicLibrary.open('libzhimiao.so')` |

## 鸿蒙注意事项

- 录音插件需自行写 ohos 侧实现（AudioCapturer），社区录音插件多数只有
  android/ios 实现。
- flutter_flutter 版本要锁定（如 3.22-ohos / 3.27-ohos Beta），不要与官方
  SDK 混用同一个 flutter 命令（用 FFLUTTER_ROOT 环境变量隔离）。
