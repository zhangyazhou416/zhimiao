# zhimiao/train/prepare_dataset.py
#
# 训练数据预处理：扫描 CatMeows 数据集（data/catmeows/dataset/*.wav），
# 为每个文件提取：
#   - 234 维声学特征（声学分支输入，来自"原始 8k 信号"——与运行时一致）
#   - 128x32 Mel 谱图（CNN 分支输入，来自"去噪后信号"——与运行时一致）
#   - 类别标签（B=0 撒娇, F=1 讨食, I=2 孤独）与猫个体分组键
# 并缓存为 npz，供 train_hybrid.py 快速迭代。
#
# 关键设计：特征提取复用 tools/reference/kt_reference.py——这套 numpy
# 实现已与 C++ 核心（dsp.cpp）做过交叉验证（特征最大相对差 <=1e-6），
# 因此训练特征与运行时特征**同源**，从机制上消除上游 Meow 项目
# "训练管线 vs Kotlin 运行时"的漂移问题。
#
# 用法：python train/prepare_dataset.py [--dataset-dir data/catmeows/dataset]
import argparse
import os
import sys
import wave

import numpy as np

# 复用交叉验证过的特征管线（脚本位于 tools/reference/）
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "tools", "reference"))
from kt_reference import denoise_audio, extract234_features, mel_spectrogram_128x32  # noqa: E402

# 类别标签映射：与推理引擎的类别顺序保持一致
LABEL_MAP = {"B": 0, "F": 1, "I": 2}
LABEL_NAMES = {0: "brushing(撒娇)", 1: "food(讨食)", 2: "isolation(孤独)"}


def load_wav_mono_8k(wav_path):
    """读取 8kHz 16bit 单声道 wav，归一化到 [-1,1] float32（与运行时 WAV 解码一致）。"""
    with wave.open(wav_path, "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channel_count = wav_file.getnchannels()
        bits = wav_file.getsampwidth() * 8
        if sample_rate != 8000 or bits != 16:
            raise ValueError(f"仅支持 8kHz/16bit，{wav_path} 是 {sample_rate}Hz/{bits}bit")
        raw = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype=np.int16)
    if channel_count > 1:
        raw = raw.reshape(-1, channel_count).mean(axis=1).astype(np.int16)
    return raw.astype(np.float32) / 32768.0


def augment_signal(signal, pitch_factor, noise_ratio=0.1, rng=None):
    """信号级数据增强（仅用于扩充训练集，验证/测试保持原样）。

    pitch_factor: 重采样因子。<1 拉长信号（音高降低），>1 压缩（音高升高）。
      猫体型差异带来 ±6% 左右的音高变化——模型应学会不靠音高认猫。
    noise_ratio: 高斯噪声 RMS 相对信号 RMS 的比例（~20dB 信噪比）。
    """
    if rng is None:
        rng = np.random.default_rng()
    # 线性重采样实现音高/语速同步偏移（与运行时 resample_linear 同款插值）
    if pitch_factor != 1.0:
        new_length = int(round(len(signal) / pitch_factor))
        positions = np.arange(new_length) * pitch_factor
        read_index = np.clip(positions.astype(np.int64), 0, len(signal) - 1)
        fraction = positions - read_index
        next_index = np.minimum(read_index + 1, len(signal) - 1)
        signal = signal[read_index] * (1.0 - fraction) + signal[next_index] * fraction
        signal = signal.astype(np.float32)
    # 加性高斯噪声
    signal_rms = float(np.sqrt(np.mean(signal * signal)) + 1e-9)
    noise = rng.normal(0.0, signal_rms * noise_ratio, size=len(signal)).astype(np.float32)
    return signal + noise


def process_one_file(task):
    """单个文件的完整处理（供多进程并行）。返回 (index, features, mel, meta...)。"""
    index, dataset_dir, wav_name = task
    signal = load_wav_mono_8k(os.path.join(dataset_dir, wav_name))
    feature_dict = extract234_features(signal)
    cleaned_signal = denoise_audio(signal)
    mel_row = mel_spectrogram_128x32(cleaned_signal).astype(np.float32)
    return index, feature_dict, mel_row


def parse_filename(filename):
    """解析 CatMeows 文件名：{上下文}_{子上下文}_{品种}_{性别}_{基因型}_{编号}.wav"""
    stem = os.path.splitext(os.path.basename(filename))[0]
    context, _sub, _breed, _sex, genotype, number = stem.split("_")
    # 猫个体分组键：基因型 + 编号百位（同一组文件全部落在同一划分中，防泄漏）
    group_key = f"{genotype}_{number[0]}xx"
    return context, group_key


def main():
    parser = argparse.ArgumentParser(description="CatMeows 训练数据预处理")
    parser.add_argument("--dataset-dir", default=os.path.join(_HERE, "..", "data", "catmeows", "dataset"))
    parser.add_argument("--output", default=os.path.join(_HERE, "..", "data", "train_cache.npz"))
    parser.add_argument("--workers", type=int, default=8, help="特征提取并行进程数")
    args = parser.parse_args()

    dataset_dir = os.path.abspath(args.dataset_dir)
    wav_files = sorted(f for f in os.listdir(dataset_dir) if f.lower().endswith(".wav"))
    if not wav_files:
        print(f"错误：{dataset_dir} 中没有 wav 文件")
        return 1
    print(f"发现 {len(wav_files)} 个 wav 文件")

    # 解析文件名 -> 标签与猫组
    labels = []
    groups = []
    for wav_name in wav_files:
        context, group_key = parse_filename(wav_name)
        labels.append(LABEL_MAP[context])
        groups.append(group_key)
    labels_array = np.asarray(labels, dtype=np.int64)
    groups_array = np.asarray(groups)

    # 多进程提取原始样本的特征与 Mel 谱
    tasks = [(index, dataset_dir, wav_name) for index, wav_name in enumerate(wav_files)]
    features_per_file = [None] * len(wav_files)
    mel_per_file = [None] * len(wav_files)
    use_mp = args.workers > 1
    if use_mp:
        import multiprocessing as mp
        try:
            with mp.Pool(processes=args.workers) as pool:
                for done, (index, feature_dict, mel_row) in enumerate(
                        pool.imap_unordered(process_one_file, tasks, chunksize=4), 1):
                    features_per_file[index] = feature_dict
                    mel_per_file[index] = mel_row
                    if done % 50 == 0 or done == len(wav_files):
                        print(f"  原始样本进度 {done}/{len(wav_files)}")
        except Exception as mp_error:  # noqa: BLE001  (多进程失败则退回单进程)
            print(f"  多进程失败({mp_error})，退回单进程")
            use_mp = False
    if not use_mp:
        for done, (index, feature_dict, mel_row) in enumerate(
                (process_one_file(task) for task in tasks), 1):
            features_per_file[index] = feature_dict
            mel_per_file[index] = mel_row
            if done % 50 == 0 or done == len(wav_files):
                print(f"  原始样本进度 {done}/{len(wav_files)}")

    feature_keys = list(features_per_file[0].keys())
    features_array = np.asarray(
        [[d.get(k, 0.0) for k in feature_keys] for d in features_per_file], dtype=np.float64)
    mel_array = np.asarray(mel_per_file, dtype=np.float32)

    # ---------------------------------------------------------------
    # 信号级增强：每个原始样本派生 2 个变体（音高↓6% / 音高↑6%，均加噪）。
    # 只有"训练划分"的样本会用到这些变体（train_hybrid 按 source_index 过滤），
    # 验证/测试永远用干净的原始样本。
    # ---------------------------------------------------------------
    print("生成增强样本（音高偏移 ±6% + 加噪）...")
    pitch_factors = (0.94, 1.06)
    aug_features = []
    aug_mel = []
    aug_source = []
    for index, wav_name in enumerate(wav_files):
        signal = load_wav_mono_8k(os.path.join(dataset_dir, wav_name))
        for variant_index, pitch_factor in enumerate(pitch_factors):
            rng = np.random.default_rng(index * 10 + variant_index)
            augmented = augment_signal(signal, pitch_factor, noise_ratio=0.1, rng=rng)
            feature_dict = extract234_features(augmented)
            cleaned_signal = denoise_audio(augmented)
            mel_row = mel_spectrogram_128x32(cleaned_signal).astype(np.float32)
            aug_features.append([feature_dict.get(k, 0.0) for k in feature_keys])
            aug_mel.append(mel_row)
            aug_source.append(index)
        if (index + 1) % 50 == 0 or index + 1 == len(wav_files):
            print(f"  增强进度 {index + 1}/{len(wav_files)}")

    features_aug_array = np.asarray(aug_features, dtype=np.float64)
    mel_aug_array = np.asarray(aug_mel, dtype=np.float32)
    source_aug_array = np.asarray(aug_source, dtype=np.int64)

    print(f"特征矩阵: {features_array.shape}（特征数 {len(feature_keys)}）")
    print(f"Mel 谱张量: {mel_array.shape}")
    print(f"类别分布: {[int((labels_array == c).sum()) for c in range(3)]} (B/F/I)")
    print(f"猫个体组数: {len(set(groups_array))}")
    print(f"增强样本: {features_aug_array.shape[0]}（每原始样本 {len(pitch_factors)} 个变体）")
    for class_index in range(3):
        in_group = {g for g, l in zip(groups_array, labels_array) if l == class_index}
        print(f"  {LABEL_NAMES[class_index]}: {len(in_group)} 个猫组")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez_compressed(
        args.output,
        features=features_array,
        mel=mel_array,
        labels=labels_array,
        groups=groups_array,
        filenames=np.asarray(wav_files),
        feature_keys=np.asarray(feature_keys),
        features_aug=features_aug_array,
        mel_aug=mel_aug_array,
        aug_source_index=source_aug_array,
    )
    print(f"缓存已写入: {os.path.abspath(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
