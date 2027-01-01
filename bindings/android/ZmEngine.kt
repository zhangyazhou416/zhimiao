// zhimiao/bindings/android/ZmEngine.kt
//
// Android 侧 Kotlin 包装（骨架）：com.zhimiao.meow.core.ZmEngine
// 用法：
//   val engine = ZmEngine.createFromAssets(context, "cat_ai_model.json")
//   val result = engine.analyzePcm(pcmByteArray, sampleCount, 1, 8000)
//   engine.close()  // 实现 AutoCloseable
//
// TODO(下一步)：与 zhimiao_jni.cpp 联调；错误码转 Kotlin 异常。
package com.zhimiao.meow.core

import android.content.Context

class ZmEngine private constructor(private val handle: Long) : AutoCloseable {

    data class Analysis(
        val probs: List<Double>,      // B/F/I 三个概率
        val topClass: Int,            // 0=B 1=F 2=I
        val confidence: Double,
        val pitchHz: Double,
        val rawDurationSec: Double,
        val cleanDurationSec: Double,
        val rmsEnergy: Double,
        val peakPos: Double
    ) {
        val labelZh: String
            get() = nativeClassLabelZh(topClass)
    }

    fun analyzePcm(interleavedPcm: ShortArray, sampleCount: Int, channelCount: Int,
                   sampleRate: Int): Analysis {
        val out = DoubleArray(10)
        val status = nativeAnalyzePcm(handle, interleavedPcm, sampleCount, channelCount,
                                      sampleRate, out)
        require(status == 0) { "zm_analyze_pcm failed: $status" }
        return Analysis(
            probs = listOf(out[0], out[1], out[2]),
            topClass = out[3].toInt(),
            confidence = out[4],
            pitchHz = out[5],
            rawDurationSec = out[6],
            cleanDurationSec = out[7],
            rmsEnergy = out[8],
            peakPos = out[9]
        )
    }

    override fun close() {
        if (handle != 0L) nativeDestroy(handle)
    }

    companion object {
        fun createFromAssets(context: Context, assetPath: String): ZmEngine {
            val bytes = context.assets.open(assetPath).use { it.readBytes() }
            val handle = nativeCreate(bytes)
            require(handle != 0L) { "模型加载失败: $assetPath" }
            return ZmEngine(handle)
        }

        @JvmStatic private external fun nativeCreate(modelJson: ByteArray): Long
        @JvmStatic private external fun nativeDestroy(handle: Long)
        @JvmStatic private external fun nativeAnalyzePcm(
            handle: Long, pcm: ShortArray, sampleCount: Int, channelCount: Int,
            sampleRate: Int, resultOut: DoubleArray
        ): Int
        @JvmStatic private external fun nativeClassLabelZh(classIndex: Int): String

        init {
            System.loadLibrary("zhimiao_jni")
        }
    }
}
