# zhimiao/train/train_hybrid.py
#
# 重训"声学 + CNN"混合模型（复刻 Meow 架构，但训练/运行时特征同源）：
#
#   声学分支: 234 特征 -> StandardScaler -> SelectKBest(200) -> LogisticRegression
#   CNN 分支: 128x32 Mel 谱 -> Conv(1->16,k3,p1)+BN+ReLU+MaxPool
#                            -> Conv(16->32,k3,p1)+BN+ReLU+MaxPool -> Linear(8192->3)
#   融合:     final = w_acoustic * 声学 + (1 - w_acoustic) * CNN（w 在验证集上扫描）
#
# 与上游 Meow 的关键差异：训练特征用 tools/reference/kt_reference.py 提取
# （已与 C++ 运行时交叉验证一致），运行时不会出现特征漂移。
#
# 分组划分：按猫个体（基因型+编号百位，共 29 组）切 train/val/test，
# 同一只猫的声音绝不跨集——衡量"对没见过的猫"的真实泛化能力。
#
# 用法：python train/train_hybrid.py [--epochs 80] [--seed 42]
import argparse
import copy
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "tools", "reference"))
from kt_reference import denoise_audio, mel_spectrogram_128x32  # noqa: E402,F401  (文档用途)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


# --------------------------------------------------------------------------
# 分组划分
# --------------------------------------------------------------------------
def split_by_cat_group(groups, labels, seed=42, min_per_class=4):
    """按猫组划分 train/val/test，反复尝试种子直到每个集合三类齐全。

    返回 (train_idx, val_idx, test_idx, used_seed)。
    """
    unique_groups = sorted(set(groups))
    rng_candidates = [seed] + [s for s in range(300) if s != seed]
    for candidate_seed in rng_candidates:
        rng = np.random.default_rng(candidate_seed)
        shuffled_groups = unique_groups.copy()
        rng.shuffle(shuffled_groups)

        # 60% 组训练、20% 组验证、20% 组测试（组数粒度粗，按组占比切）
        n_groups = len(shuffled_groups)
        n_train = max(1, int(round(n_groups * 0.60)))
        n_val = max(1, int(round(n_groups * 0.20)))
        train_groups = set(shuffled_groups[:n_train])
        val_groups = set(shuffled_groups[n_train:n_train + n_val])
        test_groups = set(shuffled_groups[n_train + n_val:])

        def group_mask(group_set):
            return np.asarray([g in group_set for g in groups])

        train_mask = group_mask(train_groups)
        val_mask = group_mask(val_groups)
        test_mask = group_mask(test_groups)
        if not (train_mask.any() and val_mask.any() and test_mask.any()):
            continue
        ok = True
        for mask in (train_mask, val_mask, test_mask):
            class_counts = [int((labels[mask] == c).sum()) for c in range(3)]
            if min(class_counts) < min_per_class:
                ok = False
                break
        if ok:
            return np.nonzero(train_mask)[0], np.nonzero(val_mask)[0], \
                np.nonzero(test_mask)[0], candidate_seed
    raise RuntimeError("300 个种子都无法满足三类齐全的分组划分，数据分布异常")


# --------------------------------------------------------------------------
# 声学分支
# --------------------------------------------------------------------------
def train_acoustic_branch(train_features, train_labels, val_features, val_labels,
                          alpha_values=(0.3, 1.0, 3.0), k_values=(100, 200)):
    """StandardScaler -> SelectKBest(k) -> LogisticRegression（类加权）。

    alpha（=1/C，正则强度）与特征数 k 在验证集上扫描，取验证准确率最高组合。
    返回最优 (scaler, selector, classifier, k, alpha)。
    """
    scaler = StandardScaler()
    scaler.fit(train_features)
    scaled_train = scaler.transform(train_features)
    scaled_val = scaler.transform(val_features)

    best_config = None
    best_val_accuracy = -1.0
    for k_value in k_values:
        selector = SelectKBest(score_func=f_classif, k=k_value)
        selector.fit(scaled_train, train_labels)
        selected_train = selector.transform(scaled_train)
        selected_val = selector.transform(scaled_val)
        for alpha_value in alpha_values:
            classifier = LogisticRegression(
                max_iter=3000, alpha=alpha_value, class_weight="balanced", random_state=0
            )
            classifier.fit(selected_train, train_labels)
            val_accuracy = float((classifier.predict(selected_val) == val_labels).mean())
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_config = (selector, classifier, k_value, alpha_value)
    selector, classifier, k_value, alpha_value = best_config
    print(f"  最优配置: k={k_value} alpha={alpha_value} val_acc={best_val_accuracy:.3f}")
    return scaler, selector, classifier, k_value, alpha_value


# --------------------------------------------------------------------------
# CNN 分支（架构严格镜像 C++ run_spectrogram_cnn）
# --------------------------------------------------------------------------
class MeowCnn(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        # dropout 仅在训练期生效（eval 模式自动关闭），不影响导出后的推理路径，
        # 导出 JSON 的 schema 与 C++ 运行时仍然完全一致
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(32 * 32 * 8, 3)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        # 与 C++ 推理一致：conv -> BN -> ReLU -> MaxPool 两轮
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        return self.fc(self.dropout(x.reshape(x.size(0), -1)))


def spectrogram_augment(mel_batch, max_time_mask=3, max_freq_mask=6):
    """SpecAugment-lite：随机遮盖少量时间列与 Mel 频带（仅训练期）。

    mel_batch: (N, 1, 128, 32)，值域 [0,1]（0 = -80dB 底）。
    """
    augmented = mel_batch.clone()
    for sample_index in range(augmented.size(0)):
        for _ in range(2):
            mask_width = int(torch.randint(1, max_time_mask + 1, (1,)))
            mask_start = int(torch.randint(0, 32 - mask_width + 1, (1,)))
            augmented[sample_index, 0, :, mask_start:mask_start + mask_width] = 0.0
        for _ in range(2):
            mask_height = int(torch.randint(1, max_freq_mask + 1, (1,)))
            mask_start = int(torch.randint(0, 128 - mask_height + 1, (1,)))
            augmented[sample_index, 0, mask_start:mask_start + mask_height, :] = 0.0
    return augmented


def train_cnn_branch(train_mel, train_labels, val_mel, val_labels, epochs=80, seed=42,
                     batch_size=32, learning_rate=3e-4):
    """训练 CNN：类平衡采样 + 谱图增强 + 早停（按验证集准确率保留最优权重）。"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 类不平衡：损失按类频率倒数加权，采样按类平衡（保证 F 类被充分学习）
    class_counts = np.bincount(train_labels, minlength=3).astype(np.float64)
    class_weights = torch.tensor(
        class_counts.sum() / np.maximum(class_counts, 1.0), dtype=torch.float32
    )
    sample_weights = 1.0 / class_weights[train_labels]
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.tensor(sample_weights, dtype=torch.double), num_samples=len(train_labels),
        replacement=True
    )

    model = MeowCnn()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    # 余弦学习率衰减：前期快、末期精修，配合早停选最优轮次
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * 0.05
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_x = torch.tensor(train_mel.reshape(-1, 1, 128, 32))
    train_y = torch.tensor(train_labels, dtype=torch.long)
    val_x = torch.tensor(val_mel.reshape(-1, 1, 128, 32))
    val_y = torch.tensor(val_labels, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size,
                              sampler=sampler, drop_last=False)

    best_val_accuracy = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(spectrogram_augment(batch_x)), batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach().item() * len(batch_x)
        scheduler.step()
        # 验证（无增强，eval 模式）
        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_accuracy = float((val_logits.argmax(dim=1) == val_y).float().mean())
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  epoch {epoch + 1}/{epochs}  loss={epoch_loss / len(train_labels):.4f}  "
                  f"val_acc={val_accuracy:.3f}  best={best_val_accuracy:.3f}")
    model.load_state_dict(best_state)
    return model, best_val_accuracy, best_epoch


# --------------------------------------------------------------------------
# 导出（schema 与 C++ engine 加载的 cat_ai_model.json 完全一致）
# --------------------------------------------------------------------------
def export_model_json(output_path, feature_keys, scaler, selector, classifier, model,
                      w_acoustic, acoustic_test_accuracy, fused_test_accuracy):
    state = model.state_dict()
    model_json = {
        "w_acoustic": float(w_acoustic),
        "hybrid_accuracy": float(fused_test_accuracy),
        "acoustic_accuracy": float(acoustic_test_accuracy),
        "feature_names": list(feature_keys),
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "selected_indices": [int(v) for v in selector.get_support(indices=True)],
        "logreg_coef": [float(v) for v in classifier.coef_.reshape(-1)],
        "logreg_intercept": [float(v) for v in classifier.intercept_],
        "cnn": {
            "conv1.weight": [float(v) for v in state["conv1.weight"].reshape(-1)],
            "conv1.bias": [float(v) for v in state["conv1.bias"].reshape(-1)],
            "bn1.weight": [float(v) for v in state["bn1.weight"].reshape(-1)],
            "bn1.bias": [float(v) for v in state["bn1.bias"].reshape(-1)],
            "bn1.running_mean": [float(v) for v in state["bn1.running_mean"].reshape(-1)],
            "bn1.running_var": [float(v) for v in state["bn1.running_var"].reshape(-1)],
            "conv2.weight": [float(v) for v in state["conv2.weight"].reshape(-1)],
            "conv2.bias": [float(v) for v in state["conv2.bias"].reshape(-1)],
            "bn2.weight": [float(v) for v in state["bn2.weight"].reshape(-1)],
            "bn2.bias": [float(v) for v in state["bn2.bias"].reshape(-1)],
            "bn2.running_mean": [float(v) for v in state["bn2.running_mean"].reshape(-1)],
            "bn2.running_var": [float(v) for v in state["bn2.running_var"].reshape(-1)],
            "fc.weight": [float(v) for v in state["fc.weight"].reshape(-1)],
            "fc.bias": [float(v) for v in state["fc.bias"].reshape(-1)],
        },
    }
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(model_json, output_file)
    print(f"模型已导出: {os.path.abspath(output_path)} "
          f"({os.path.getsize(output_path) // 1024} KB)")


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="重训混合猫叫分类模型")
    parser.add_argument("--cache", default=os.path.join(_HERE, "..", "data", "train_cache.npz"))
    parser.add_argument("--output-model", default=os.path.join(
        _HERE, "..", "assets", "models", "cat_ai_model.json"))
    parser.add_argument("--report", default=os.path.join(_HERE, "..", "data", "train_report.json"))
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-cnn", type=int, default=160)
    args = parser.parse_args()

    print("== 1. 加载缓存 ==")
    cache = np.load(os.path.abspath(args.cache), allow_pickle=False)
    features = cache["features"]
    mel = cache["mel"]
    labels = cache["labels"]
    groups = [str(g) for g in cache["groups"]]
    filenames = [str(f) for f in cache["filenames"]]
    feature_keys = [str(k) for k in cache["feature_keys"]]
    features_aug = cache["features_aug"]
    mel_aug = cache["mel_aug"]
    aug_source = cache["aug_source_index"]
    print(f"原始样本 {features.shape[0]}，增强变体 {features_aug.shape[0]}，"
          f"特征 {features.shape[1]}，猫组 {len(set(groups))}")

    print("== 2. 按猫组划分 ==")
    train_idx, val_idx, test_idx, used_seed = split_by_cat_group(groups, labels, seed=args.seed)
    print(f"种子 {used_seed}: train {len(train_idx)} / val {len(val_idx)} / test {len(test_idx)}")
    for split_name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        counts = [int((labels[indices] == c).sum()) for c in range(3)]
        print(f"  {split_name}: B={counts[0]} F={counts[1]} I={counts[2]}")

    # 训练集扩充：并入训练样本的增强变体（音高偏移+加噪），验证/测试保持干净。
    # 增强变体继承源样本的标签；它们只可能来自 train 划分，因此不会泄漏。
    train_source = set(train_idx.tolist())
    aug_mask = np.asarray([s in train_source for s in aug_source])
    train_aug_rows = np.nonzero(aug_mask)[0]
    train_features = np.concatenate([features[train_idx], features_aug[train_aug_rows]])
    train_mel = np.concatenate([mel[train_idx], mel_aug[train_aug_rows]])
    train_labels = np.concatenate([labels[train_idx], labels[aug_source[train_aug_rows]]])
    print(f"  扩充后训练集: {len(train_features)}（+{len(train_aug_rows)} 个增强变体）")

    print("== 3. 声学分支 ==")
    scaler, selector, classifier, chosen_k, chosen_alpha = train_acoustic_branch(
        train_features, train_labels, features[val_idx], labels[val_idx]
    )

    print("== 4. CNN 分支 ==")
    model, best_val_accuracy, best_epoch = train_cnn_branch(
        train_mel, train_labels, mel[val_idx], labels[val_idx],
        epochs=args.epochs_cnn, seed=used_seed
    )
    print(f"  最优验证准确率: {best_val_accuracy:.3f}（epoch {best_epoch}）")

    print("== 5. 融合权重扫描（验证集） ==")
    # 各分支验证集概率
    scaled_val = scaler.transform(features[val_idx])
    acoustic_val_probs = classifier.predict_proba(selector.transform(scaled_val))
    model.eval()
    with torch.no_grad():
        cnn_val_logits = model(torch.tensor(mel[val_idx].reshape(-1, 1, 128, 32)))
        cnn_val_probs = torch.softmax(cnn_val_logits, dim=1).numpy()
    val_labels = labels[val_idx]

    best_w, best_val_fused = 0.45, -1.0
    for w in np.arange(0.0, 1.0001, 0.05):
        fused = w * acoustic_val_probs + (1.0 - w) * cnn_val_probs
        accuracy = float((fused.argmax(axis=1) == val_labels).mean())
        if accuracy > best_val_fused:
            best_val_fused, best_w = accuracy, float(w)
    print(f"  最优 w_acoustic={best_w:.2f}  val_fused_acc={best_val_fused:.3f}")

    print("== 6. 最终模型：在 train+val 上重训 ==")
    # 超参（k/alpha/w/轮次）已全部用验证集选定；现在把验证集并入训练集重训，
    # 榨干这 440 个样本的价值。测试集从头到尾不参与任何选择。
    non_test_orig = np.concatenate([train_idx, val_idx])
    non_test_source = set(non_test_orig.tolist())
    final_aug_rows = np.nonzero([s in non_test_source for s in aug_source])[0]
    final_features = np.concatenate([features[non_test_orig], features_aug[final_aug_rows]])
    final_mel = np.concatenate([mel[non_test_orig], mel_aug[final_aug_rows]])
    final_labels = np.concatenate([labels[non_test_orig], labels[aug_source[final_aug_rows]]])
    print(f"  最终训练集: {len(final_features)}（原始 {len(non_test_orig)} + 增强 {len(final_aug_rows)}）")

    scaler, selector, classifier, _, _ = train_acoustic_branch(
        final_features, final_labels, features[val_idx], labels[val_idx],
        alpha_values=(chosen_alpha,), k_values=(chosen_k,)
    )
    model, _, _ = train_cnn_branch(final_mel, final_labels, mel[val_idx], labels[val_idx],
                                   epochs=max(best_epoch, 20), seed=used_seed)

    print("== 7. 测试集评估 ==")
    scaled_test = scaler.transform(features[test_idx])
    acoustic_test_probs = classifier.predict_proba(selector.transform(scaled_test))
    model.eval()
    with torch.no_grad():
        cnn_test_logits = model(torch.tensor(mel[test_idx].reshape(-1, 1, 128, 32)))
        cnn_test_probs = torch.softmax(cnn_test_logits, dim=1).numpy()
    test_labels = labels[test_idx]
    acoustic_test_accuracy = float((acoustic_test_probs.argmax(axis=1) == test_labels).mean())
    cnn_test_accuracy = float((cnn_test_probs.argmax(axis=1) == test_labels).mean())
    fused_test = best_w * acoustic_test_probs + (1.0 - best_w) * cnn_test_probs
    fused_test_accuracy = float((fused_test.argmax(axis=1) == test_labels).mean())
    print(f"  声学分支: {acoustic_test_accuracy:.3f}")
    print(f"  CNN 分支: {cnn_test_accuracy:.3f}")
    print(f"  融合(w={best_w:.2f}): {fused_test_accuracy:.3f}")
    print("  混淆矩阵(行=真实 B/F/I, 列=预测 B/F/I):")
    confusion = np.zeros((3, 3), dtype=int)
    for true_label, predicted_label in zip(test_labels, fused_test.argmax(axis=1)):
        confusion[true_label, predicted_label] += 1
    for row in confusion:
        print("   ", row.tolist())

    print("== 7. 导出 ==")
    export_model_json(os.path.abspath(args.output_model), feature_keys, scaler, selector,
                      classifier, model, best_w, acoustic_test_accuracy, fused_test_accuracy)

    report = {
        "seed": used_seed,
        "acoustic_config": {"select_k": chosen_k, "alpha": chosen_alpha},
        "split_sizes": {"train": int(len(train_idx)), "val": int(len(val_idx)),
                        "test": int(len(test_idx))},
        "class_counts": {name: {split: int((labels[idx] == c).sum())
                                for split, idx in
                                (("train", train_idx), ("val", val_idx), ("test", test_idx))}
                         for name, c in (("B", 0), ("F", 1), ("I", 2))},
        "cnn_best_val_accuracy": best_val_accuracy,
        "cnn_best_epoch": best_epoch,
        "w_acoustic": best_w,
        "test_accuracy": {"acoustic": acoustic_test_accuracy, "cnn": cnn_test_accuracy,
                          "fused": fused_test_accuracy},
        "confusion_matrix": confusion.tolist(),
        "test_filenames": [filenames[i] for i in test_idx],
    }
    with open(os.path.abspath(args.report), "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
    print(f"训练报告: {os.path.abspath(args.report)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
