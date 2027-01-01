# zhimiao/tools/reference/kt_reference.py
#
# 独立参考实现：把 Meow 的 AudioDsp.kt + CatAiInferenceEngine.kt（MIT）
# 用 numpy 逐行转录一遍，与 C++ 核心的输出做数值对比。
# 目的：确认 C++ 移植忠实于 Kotlin 原版——两份独立实现的数值一致，
# 就能把偏差范围锁定在"上游 Kotlin 与其训练管线之间"。
#
# 用法:
#   python kt_reference.py <模型.json> --cpp-dump <cpp导出.json> <样本1.wav> [...]
# （cpp导出.json 由 feature_debug.exe --json-features 生成）
import json
import math
import sys
import wave

import numpy as np

TARGET_SR = 8000
TARGET_SAMPLES = 16000


# --------------------------------------------------------------------------
# 预处理（对应 Kotlin AudioDsp.denoiseAudio / trimSilence）
# --------------------------------------------------------------------------
def biquad(x, b0, b1, b2, a1, a2):
    """二阶 IIR 直接 I 型，初始状态 0（与 Kotlin 一致）。"""
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(len(x)):
        xi = x[i]
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        y[i] = yi
        x2, x1 = x1, xi
        y2, y1 = y1, yi
    return y


def butterworth_high_pass_70hz(x, sr):
    if len(x) < 12:
        return x.copy()
    fc = 70.0
    k = math.tan(math.pi * fc / sr)
    sqrt2 = math.sqrt(2.0)
    norm = 1.0 / (1.0 + sqrt2 * k + k * k)
    b0, b1, b2 = norm, -2.0 * norm, norm
    a1 = 2.0 * (k * k - 1.0) * norm
    a2 = (1.0 - sqrt2 * k + k * k) * norm
    forward = biquad(x, b0, b1, b2, a1, a2)
    backward = biquad(forward[::-1].copy(), b0, b1, b2, a1, a2)
    return backward[::-1].copy()


def rms_frames(y, frame_length, hop_length):
    if len(y) == 0:
        return np.array([0.0])
    n_frames = max(1, 1 + (len(y) - frame_length) // hop_length)
    out = np.zeros(n_frames)
    for f in range(n_frames):
        start = f * hop_length
        end = min(len(y), start + frame_length)
        seg = y[start:end]
        out[f] = math.sqrt(float(np.sum(seg * seg)) / max(1, end - start))
    return out


def trim_silence(y, top_db=25.0, frame_length=512, hop_length=128):
    if len(y) <= frame_length:
        return y.copy()
    frames = rms_frames(y, frame_length, hop_length)
    if len(frames) == 0:
        return y.copy()
    max_rms = float(frames.max())
    if max_rms <= 1e-9:
        return y.copy()
    threshold = max_rms * 10.0 ** (-top_db / 20.0)
    loud = np.nonzero(frames >= threshold)[0]
    if len(loud) == 0:
        return y.copy()
    start_frame, end_frame = int(loud[0]), int(loud[-1])
    start = min(max(0, start_frame * hop_length), len(y) - 1)
    end = min(max(start + 1, end_frame * hop_length + frame_length), len(y))
    return y[start:end].copy()


def denoise_audio(y, sr=TARGET_SR):
    if len(y) == 0:
        return np.zeros(0)
    mean = float(np.mean(y))
    dc_removed = y - mean
    filtered = butterworth_high_pass_70hz(dc_removed, sr)
    as_float = filtered.astype(np.float32)
    trimmed = trim_silence(as_float, 25.0)
    if len(trimmed) >= int(sr * 0.25):
        return trimmed
    return as_float


def zcr_frames(y, frame_length, hop_length):
    n_frames = max(1, 1 + (len(y) - frame_length) // hop_length)
    out = np.zeros(n_frames)
    for f in range(n_frames):
        start = f * hop_length
        end = min(len(y), start + frame_length)
        seg = y[start:end]
        crossings = int(np.sum((seg[1:] >= 0) & (seg[:-1] < 0)) +
                        np.sum((seg[1:] < 0) & (seg[:-1] >= 0)))
        out[f] = crossings / max(1, end - start)
    return out


# --------------------------------------------------------------------------
# STFT / Mel（对应 Kotlin stftPowerSpectrogram / buildMelFilterbank）
# --------------------------------------------------------------------------
def stft_power(y, n_fft, hop_length, center=True):
    if center:
        pad = n_fft // 2
        padded = np.concatenate([np.zeros(pad, dtype=np.float32), y,
                                 np.zeros(pad, dtype=np.float32)])
    else:
        if len(y) >= n_fft:
            padded = y.copy()
        else:
            padded = np.zeros(n_fft, dtype=np.float32)
            padded[:len(y)] = y
    n_frames = max(1, 1 + (len(padded) - n_fft) // hop_length)
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))
    spec = np.zeros((n_fft // 2 + 1, n_frames))
    for f in range(n_frames):
        start = f * hop_length
        seg = padded[start:start + n_fft]
        if len(seg) < n_fft:
            seg = np.concatenate([seg, np.zeros(n_fft - len(seg))])
        spec[:, f] = np.abs(np.fft.rfft(seg.astype(np.float64) * window)) ** 2
    return spec


def hz_to_mel(hz):
    f_sp = 200.0 / 3.0
    if hz >= 1000.0:
        return (1000.0 / f_sp) + math.log(hz / 1000.0) / (math.log(6.4) / 27.0)
    return hz / f_sp


def mel_to_hz(mel):
    f_sp = 200.0 / 3.0
    if mel >= 1000.0 / f_sp:
        return 1000.0 * math.exp((math.log(6.4) / 27.0) * (mel - 1000.0 / f_sp))
    return f_sp * mel


def mel_filterbank(sr, n_fft, n_mels):
    n_bins = n_fft // 2 + 1
    mel_min, mel_max = hz_to_mel(0.0), hz_to_mel(sr / 2.0)
    mel_points = np.array([mel_min + i * (mel_max - mel_min) / (n_mels + 1)
                           for i in range(n_mels + 2)])
    hz_points = np.array([mel_to_hz(m) for m in mel_points])
    fft_freqs = np.arange(n_bins) * (sr / 2.0) / (n_bins - 1)
    weights = np.zeros((n_mels, n_bins))
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        enorm = 2.0 / max(1e-9, f_right - f_left)
        lower = (fft_freqs - f_left) / max(1e-9, f_center - f_left)
        upper = (f_right - fft_freqs) / max(1e-9, f_right - f_center)
        weights[m] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return weights


def mel_spectrogram_128x32(y_clean, sr=TARGET_SR):
    padded = np.zeros(TARGET_SAMPLES, dtype=np.float32)
    copy_len = min(len(y_clean), TARGET_SAMPLES)
    padded[:copy_len] = y_clean[:copy_len]
    spec = stft_power(padded, 2048, 512, center=True)
    bank = mel_filterbank(sr, 2048, 128)
    n_frames = min(32, spec.shape[1])
    mel_raw = np.zeros(128 * 32)
    max_power = 1e-10
    for m in range(128):
        for t in range(n_frames):
            s = float(np.dot(bank[m], spec[:, t]))
            mel_raw[m * 32 + t] = s
            max_power = max(max_power, s)
    mel_db = np.maximum(-80.0, 10.0 * np.log10(np.maximum(1e-10, mel_raw) / max_power))
    mel_db = mel_db.reshape(128, 32)
    min_db, max_db = mel_db.min(), mel_db.max()
    denom = (max_db - min_db) + 1e-6
    return ((mel_db - min_db) / denom).astype(np.float32).reshape(-1)


# --------------------------------------------------------------------------
# YIN 基频（对应 Kotlin estimateYinPitch）
# --------------------------------------------------------------------------
def yin_pitch(y, sr=TARGET_SR, f_min=150.0, f_max=2000.0, frame_length=1024, hop_length=256):
    if len(y) < frame_length:
        return np.zeros(0)
    tau_min = max(2, int(sr / f_max))
    tau_max = min(frame_length // 2 - 1, int(sr / f_min))
    if tau_max <= tau_min:
        return np.zeros(0)
    n_frames = max(1, 1 + (len(y) - frame_length) // hop_length)
    inner = frame_length - tau_max
    pitches = np.zeros(n_frames)
    for f in range(n_frames):
        offset = f * hop_length
        if offset + frame_length > len(y):
            break
        frame = y[offset:offset + frame_length].astype(np.float64)
        diff = np.zeros(tau_max + 1)
        for tau in range(1, tau_max + 1):
            d = frame[:inner] - frame[tau:tau + inner]
            diff[tau] = float(np.sum(d * d))
        cmnd = np.ones(tau_max + 1)
        running = 0.0
        for tau in range(1, tau_max + 1):
            running += diff[tau]
            cmnd[tau] = diff[tau] * tau / running if running > 0.0 else 1.0
        best = -1
        for tau in range(tau_min, tau_max + 1):
            if cmnd[tau] < 0.15:
                t = tau
                while t + 1 <= tau_max and cmnd[t + 1] < cmnd[t]:
                    t += 1
                best = t
                break
        if best == -1:
            best = tau_min + int(np.argmin(cmnd[tau_min:tau_max + 1]))
        pitches[f] = sr / best if best > 0 else 0.0
    return pitches


# --------------------------------------------------------------------------
# 统计工具（与 Kotlin 私有函数一一对应）
# --------------------------------------------------------------------------
def std_of(arr):
    if len(arr) == 0:
        return 0.0
    return float(np.sqrt(np.sum((arr - arr.mean()) ** 2) / len(arr)))


def skewness(arr):
    if len(arr) <= 3:
        return 0.0
    m = float(arr.mean())
    s = std_of(arr)
    if s < 1e-9:
        return 0.0
    z = (arr - m) / s
    return float(np.sum(z ** 3) / len(arr))


def linear_slope(arr):
    if len(arr) < 2:
        return 0.0
    n = len(arr)
    xm = (n - 1) / 2.0
    ym = float(arr.mean())
    dx = np.arange(n) - xm
    den = float(np.sum(dx * dx))
    return float(np.sum(dx * (arr - ym)) / den) if den > 1e-12 else 0.0


def quadratic_curvature(arr):
    if len(arr) < 3:
        return 0.0
    return 2.0 * (float(arr[0]) - 2.0 * float(arr[len(arr) // 2]) + float(arr[-1]))


def percentile_of(sorted_arr, p):
    if len(sorted_arr) == 0:
        return 0.0
    idx = (p / 100.0) * (len(sorted_arr) - 1)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo >= len(sorted_arr):
        return float(sorted_arr[-1])
    if hi >= len(sorted_arr):
        hi = len(sorted_arr) - 1
    frac = idx - lo
    return float(sorted_arr[lo] * (1 - frac) + sorted_arr[hi] * frac)


def compute_delta(mat, cols):
    out = np.zeros_like(mat)
    for c in range(cols):
        prev_c, next_c = max(0, c - 1), min(cols - 1, c + 1)
        out[:, c] = (mat[:, next_c] - mat[:, prev_c]) * 0.5
    return out


# --------------------------------------------------------------------------
# 234 维特征（对应 Kotlin extract234Features）
# --------------------------------------------------------------------------
def extract234_features(y, sr=TARGET_SR):
    feats = {}
    if len(y) == 0:
        return feats
    raw_duration = len(y) / sr
    y_trimmed = trim_silence(y, 25.0)
    if len(y_trimmed) < int(sr * 0.2):
        y_trimmed = y.copy()
    y_clean = denoise_audio(y, sr)

    duration = len(y_trimmed) / sr
    feats["duration"] = duration
    feats["duration_ratio"] = duration / (raw_duration + 1e-6)

    rms = rms_frames(y_trimmed, 512, 256)
    feats["rms_mean"] = float(rms.mean())
    feats["rms_std"] = std_of(rms)
    feats["rms_max"] = float(rms.max())
    feats["rms_skew"] = skewness(rms)

    zcr = zcr_frames(y_trimmed, 512, 256)
    feats["zcr_mean"] = float(zcr.mean())
    feats["zcr_std"] = std_of(zcr)

    spec = stft_power(y_trimmed, 512, 256, center=True)
    n_bins, n_frames = spec.shape
    freqs = np.arange(n_bins) * (sr / 2.0) / (n_bins - 1)
    mag = np.sqrt(np.maximum(0.0, spec))

    cent = np.zeros(n_frames)
    bw = np.zeros(n_frames)
    ro85 = np.zeros(n_frames)
    ro95 = np.zeros(n_frames)
    flat = np.zeros(n_frames)
    for t in range(n_frames):
        m = mag[:, t]
        p = spec[:, t] + 1e-12
        mag_sum = float(m.sum())
        c = float(np.dot(freqs, m) / mag_sum) if mag_sum > 1e-12 else 0.0
        cent[t] = c
        bw_sum = float(np.sum(m * (freqs - c) ** 2))
        cum = np.cumsum(p)
        total = cum[-1]
        ro85[t] = freqs[int(np.argmax(cum >= 0.85 * total))] if np.any(cum >= 0.85 * total) else freqs[-1]
        ro95[t] = freqs[int(np.argmax(cum >= 0.95 * total))] if np.any(cum >= 0.95 * total) else freqs[-1]
        geo = math.exp(float(np.log(p).mean()))
        arith = float(p.mean())
        flat[t] = geo / arith if arith > 1e-12 else 0.0
        bw[t] = math.sqrt(bw_sum / mag_sum) if mag_sum > 1e-12 else 0.0

    feats["cent_mean"] = float(cent.mean())
    feats["cent_std"] = std_of(cent)
    feats["cent_min"] = float(cent.min())
    feats["cent_max"] = float(cent.max())
    feats["bw_mean"] = float(bw.mean())
    feats["bw_std"] = std_of(bw)
    feats["rolloff85_mean"] = float(ro85.mean())
    feats["rolloff85_std"] = std_of(ro85)
    feats["rolloff95_mean"] = float(ro95.mean())
    feats["rolloff95_std"] = std_of(ro95)
    feats["flatness_mean"] = float(flat.mean())
    feats["flatness_std"] = std_of(flat)

    band_edges = [0.0, 100.0, 200.0, 400.0, 800.0, 4001.0]
    for band in range(5):
        lo, hi = band_edges[band], band_edges[band + 1]
        band_mask = (freqs >= lo) & (freqs < hi)
        bc = np.zeros(n_frames)
        for t in range(n_frames):
            vals = sorted(mag[band_mask, t].tolist())
            if len(vals) >= 2:
                q = max(1, int(len(vals) * 0.2))
                valley = sum(vals[:q]) / q
                peak = sum(vals[-q:]) / q
                bc[t] = 10.0 * math.log10((peak + 1e-9) / (valley + 1e-9))
        feats[f"contrast_mean_{band}"] = float(bc.mean())
        feats[f"contrast_std_{band}"] = std_of(bc)

    mel_bank = mel_filterbank(sr, 512, 40)
    log_mel = np.zeros((40, n_frames))
    max_m = 1e-10
    for m in range(40):
        for t in range(n_frames):
            s = float(np.dot(mel_bank[m], spec[:, t]))
            log_mel[m, t] = s
            max_m = max(max_m, s)
    log_mel = np.maximum(-80.0, 10.0 * np.log10(np.maximum(1e-10, log_mel) / max_m))
    n_mfcc = 20
    mfcc = np.zeros((n_mfcc, n_frames))
    dct_scale = math.sqrt(2.0 / 40)
    for c in range(n_mfcc):
        norm = math.sqrt(1.0 / 40) if c == 0 else dct_scale
        cos_table = np.cos(math.pi * c * (np.arange(40) + 0.5) / 40)
        mfcc[c] = norm * (log_mel.T @ cos_table)
    delta = compute_delta(mfcc, n_frames)
    delta2 = compute_delta(delta, n_frames)
    for i in range(n_mfcc):
        row, d1, d2 = mfcc[i], delta[i], delta2[i]
        feats[f"mfcc_mean_{i}"] = float(row.mean())
        feats[f"mfcc_std_{i}"] = std_of(row)
        feats[f"mfcc_max_{i}"] = float(row.max())
        feats[f"mfcc_min_{i}"] = float(row.min())
        feats[f"mfcc_delta_mean_{i}"] = float(d1.mean())
        feats[f"mfcc_delta_std_{i}"] = std_of(d1)
        feats[f"mfcc_delta2_mean_{i}"] = float(d2.mean())
        feats[f"mfcc_delta2_std_{i}"] = std_of(d2)

    f0_all = yin_pitch(y_trimmed, sr)
    valid_f0 = f0_all[(f0_all >= 160.0) & (f0_all <= 1950.0)]
    if len(valid_f0) > 3:
        feats["f0_mean"] = float(valid_f0.mean())
        feats["f0_std"] = std_of(valid_f0)
        feats["f0_min"] = float(valid_f0.min())
        feats["f0_max"] = float(valid_f0.max())
        feats["f0_range"] = float(valid_f0.max() - valid_f0.min())
        feats["f0_voiced_ratio"] = len(valid_f0) / max(1, len(f0_all))
        feats["f0_slope"] = linear_slope(valid_f0)
    else:
        for key in ["f0_mean", "f0_std", "f0_min", "f0_max", "f0_range",
                    "f0_voiced_ratio", "f0_slope"]:
            feats[key] = 0.0

    chroma = np.zeros((12, n_frames))
    for t in range(n_frames):
        for b in range(1, n_bins):
            freq = freqs[b]
            if 65.0 <= freq <= 2000.0:
                midi = 69.0 + 12.0 * math.log2(freq / 440.0)
                pc = int(math.floor(midi + 0.5)) % 12  # Kotlin roundToInt 半值向上取
                chroma[pc, t] += spec[b, t]
        norm = float(chroma[:, t].sum())
        if norm > 1e-12:
            chroma[:, t] /= norm
    for i in range(12):
        feats[f"chroma_mean_{i}"] = float(chroma[i].mean())
        feats[f"chroma_std_{i}"] = std_of(chroma[i])

    rms_clean = rms_frames(y_clean, 256, 128)
    peak_idx = int(np.argmax(rms_clean))
    feats["rms_peak_pos"] = peak_idx / max(1, len(rms_clean))
    feats["rms_decay_slope"] = (linear_slope(rms_clean[peak_idx:])
                                if peak_idx < len(rms_clean) - 2 else 0.0)

    clean_spec = stft_power(y_clean, 512, 128, center=True)
    cf_bins, cf_frames = clean_spec.shape
    clean_freqs = np.arange(cf_bins) * (sr / 2.0) / (cf_bins - 1)
    flux = np.zeros(cf_frames)
    ro25 = np.zeros(cf_frames)
    ro50 = np.zeros(cf_frames)
    mag_clean = np.sqrt(clean_spec)
    for t in range(cf_frames):
        total = float(clean_spec[:, t].sum() + cf_bins * 1e-12)
        if t > 0:
            d = mag_clean[:, t] - mag_clean[:, t - 1]
            flux[t] = float(np.sum(d[d > 0])) / cf_bins
        cum = np.cumsum(clean_spec[:, t] + 1e-12)
        ro25[t] = clean_freqs[int(np.argmax(cum >= 0.25 * total))] if np.any(cum >= 0.25 * total) else clean_freqs[-1]
        ro50[t] = clean_freqs[int(np.argmax(cum >= 0.50 * total))] if np.any(cum >= 0.50 * total) else clean_freqs[-1]
    feats["flux_mean"] = float(flux.mean())
    feats["flux_std"] = std_of(flux)
    feats["flux_max"] = float(flux.max())
    feats["rolloff_25_mean"] = float(ro25.mean())
    feats["rolloff_25_std"] = std_of(ro25)
    feats["rolloff_50_mean"] = float(ro50.mean())
    feats["rolloff_50_std"] = std_of(ro50)

    f0_clean = yin_pitch(y_clean, sr)
    valid_clean = f0_clean[(f0_clean >= 160.0) & (f0_clean <= 1950.0)]
    if len(valid_clean) > 4:
        s = np.sort(valid_clean)
        feats["f0_median"] = percentile_of(s, 50.0)
        feats["f0_iqr"] = percentile_of(s, 75.0) - percentile_of(s, 25.0)
        feats["f0_curvature"] = quadratic_curvature(valid_clean)
        jitter = float(np.mean(np.abs(np.diff(valid_clean))))
        feats["f0_jitter"] = jitter / (float(valid_clean.mean()) + 1e-6)
    else:
        feats["f0_median"] = 0.0
        feats["f0_iqr"] = 0.0
        feats["f0_curvature"] = 0.0
        feats["f0_jitter"] = 0.0
    return feats


# --------------------------------------------------------------------------
# 引擎（对应 Kotlin CatAiInferenceEngine）
# --------------------------------------------------------------------------
def softmax3(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / max(s, 1e-12) for e in exps]


def conv2d_3x3_pad1(x, weight, bias, in_c, h, w, out_c):
    """float32 卷积（numpy 实现的累加顺序与 Kotlin 不同，允许 ~1e-5 相对差）"""
    padded = np.zeros((in_c, h + 2, w + 2), dtype=np.float32)
    padded[:, 1:1 + h, 1:1 + w] = x.reshape(in_c, h, w)
    out = np.empty((out_c, h, w), dtype=np.float32)
    w_tensor = weight.reshape(out_c, in_c, 3, 3)
    for oc in range(out_c):
        acc = np.full((h, w), bias[oc], dtype=np.float32)
        for ic in range(in_c):
            for ky in range(3):
                for kx in range(3):
                    acc += padded[ic, ky:ky + h, kx:kx + w] * w_tensor[oc, ic, ky, kx]
        out[oc] = acc
    return out


def bn_relu(x, gamma, beta, mean, var):
    eps = np.float32(1e-5)
    scale = gamma / np.sqrt(var + eps)   # (C,)
    shift = beta - mean * scale          # (C,)
    scale = scale.reshape(-1, 1, 1)      # 广播到 (C, H, W)
    shift = shift.reshape(-1, 1, 1)
    return np.maximum(np.float32(0.0), x * scale + shift)


def maxpool2x2(x, c, h, w):
    return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4)).reshape(-1)


def run_engine(model, y_raw, y_clean):
    """返回 (声学概率, CNN 概率, 融合概率)。y_raw 用于声学分支（原始 8k）。"""
    feat_map = extract234_features(y_raw, TARGET_SR)
    names = model["feature_names"]
    mean = model["scaler_mean"]
    scale = model["scaler_scale"]
    scaled = np.zeros(len(names))
    for i, name in enumerate(names):
        raw = feat_map.get(name, 0.0)
        if not math.isfinite(raw):
            raw = 0.0
        s = scale[i] if scale[i] > 1e-12 else 1.0
        scaled[i] = (raw - mean[i]) / s
    sel = model["selected_indices"]
    coef = model["logreg_coef"]
    intercept = model["logreg_intercept"]
    acoustic = softmax3([
        intercept[c] + sum(coef[c * len(sel) + j] * scaled[sel[j]]
                           for j in range(len(sel)))
        for c in range(3)
    ])

    mel = mel_spectrogram_128x32(y_clean, TARGET_SR)
    cnn = model["cnn"]
    x = conv2d_3x3_pad1(mel, np.array(cnn["conv1.weight"], dtype=np.float32),
                        np.array(cnn["conv1.bias"], dtype=np.float32), 1, 128, 32, 16)
    x = bn_relu(x, np.array(cnn["bn1.weight"], dtype=np.float32),
                np.array(cnn["bn1.bias"], dtype=np.float32),
                np.array(cnn["bn1.running_mean"], dtype=np.float32),
                np.array(cnn["bn1.running_var"], dtype=np.float32))
    x = maxpool2x2(x, 16, 128, 32)
    x = conv2d_3x3_pad1(x, np.array(cnn["conv2.weight"], dtype=np.float32),
                        np.array(cnn["conv2.bias"], dtype=np.float32), 16, 64, 16, 32)
    x = bn_relu(x, np.array(cnn["bn2.weight"], dtype=np.float32),
                np.array(cnn["bn2.bias"], dtype=np.float32),
                np.array(cnn["bn2.running_mean"], dtype=np.float32),
                np.array(cnn["bn2.running_var"], dtype=np.float32))
    x = maxpool2x2(x, 32, 64, 16)
    fc_w = np.array(cnn["fc.weight"]).reshape(3, -1)
    fc_b = np.array(cnn["fc.bias"])
    cnn_probs = softmax3((fc_w @ x.astype(np.float64) + fc_b).tolist())

    w_acoustic = model.get("w_acoustic", 0.45)
    fused = [w_acoustic * a + (1 - w_acoustic) * c for a, c in zip(acoustic, cnn_probs)]
    return acoustic, cnn_probs, fused


def load_wav_mono(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        assert w.getsampwidth() == 2, "仅支持 16bit 测试样本"
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    mono = raw.reshape(-1, channels).mean(axis=1) / 32768.0
    return mono.astype(np.float32), sr


def main():
    args = sys.argv[1:]
    cpp_dump = None
    if "--cpp-dump" in args:
        idx = args.index("--cpp-dump")
        cpp_dump = args[idx + 1]
        del args[idx:idx + 2]
    model_path, wavs = args[0], args[1:]
    with open(model_path, encoding="utf-8") as f:
        model = json.load(f)

    cpp_results = {}
    if cpp_dump:
        with open(cpp_dump, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue  # 跳过非 JSON 的状态行
                entry = json.loads(line)
                cpp_results[entry["file"].replace("\\", "/").split("/")[-1]] = entry

    for wav_path in wavs:
        mono, sr = load_wav_mono(wav_path)
        name = wav_path.replace("\\", "/").split("/")[-1]
        print(f"\n===== {name} =====")
        if sr != TARGET_SR:
            print("  (非 8kHz，参考实现跳过重采样)")
        # denoise 在引擎内部完成：声学分支吃原始 8k，CNN 分支吃去噪信号
        y_clean = denoise_audio(mono)
        acoustic, cnn_probs, fused = run_engine(model, mono, y_clean)
        print(f"  Python 参考: 声学={['%.4f' % p for p in acoustic]}")
        print(f"  Python 参考: CNN  =['%.4f' % p for p in cnn_probs]")
        print(f"  Python 参考: 融合={['%.4f' % p for p in fused]} top={'BFI'[int(np.argmax(fused))]}")

        if name in cpp_results:
            entry = cpp_results[name]
            cpp_feats = entry["features"]
            py_feats = extract234_features(mono)
            worst = []
            for key, py_value in py_feats.items():
                cpp_value = cpp_feats.get(key, 0.0)
                denom = max(1e-12, abs(py_value), abs(cpp_value))
                rel = abs(py_value - cpp_value) / denom
                worst.append((rel, key, py_value, cpp_value))
            worst.sort(reverse=True)
            print(f"  特征对比: {len(worst)} 项, 最大相对差前 6:")
            for rel, key, py_value, cpp_value in worst[:6]:
                print(f"    {key:<24} py={py_value:.8g} cpp={cpp_value:.8g} rel={rel:.2e}")
            max_prob_diff = max(abs(a - b) for a, b in zip(fused, entry["fused_probs"]))
            print(f"  融合概率最大绝对差: {max_prob_diff:.3e}")
        else:
            print("  (无对应 C++ 导出，跳过对比)")


if __name__ == "__main__":
    main()
