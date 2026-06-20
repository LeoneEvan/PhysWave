"""
Data splitting and class weight computation.
Mostly unchanged from PyTorch version since it uses numpy/sklearn.
Only change: get_class_weight_tensor returns tf.Tensor instead of torch.Tensor.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

class_weight: np.ndarray | None = None
scaler: RobustScaler | None = None


def split(
    path_list: list[str],
    fish_number: int,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 10,
):
    global class_weight, scaler

    all_paths = []
    all_signals = []
    all_labels = []

    print("=" * 50)
    print("正在加载数据...")
    print("=" * 50)

    for label_idx, csv_path in enumerate(path_list):
        try:
            df = pd.read_csv(csv_path)
            print(f"类别 {label_idx}: {csv_path.split('/')[-1]} - {len(df)} 样本")
        except Exception as e:
            print(f"Error reading {csv_path}: {e}")
            continue

        df.columns = range(df.shape[1])
        paths = df.iloc[:, 0].values
        signals = df.iloc[:, 1:].values.astype(np.float32)

        labels = np.full(len(paths), label_idx, dtype=np.int64)

        all_paths.extend(paths)
        all_signals.append(signals)
        all_labels.extend(labels)

    all_paths = np.array(all_paths)
    all_signals = np.vstack(all_signals).astype(np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)

    print(f"\n总样本数: {len(all_paths)}")
    print(f"信号特征维度: {all_signals.shape}")

    print("\n正在标准化信号数据...")

    signal_part = all_signals[:, 5:305].copy()
    signal_part = np.nan_to_num(signal_part, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = RobustScaler()
    signal_part_scaled = scaler.fit_transform(signal_part)

    signal_part_scaled = np.nan_to_num(signal_part_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    signal_part_scaled = np.clip(signal_part_scaled, -5.0, 5.0)

    all_signals[:, 5:305] = signal_part_scaled

    print(f"信号范围: [{np.min(signal_part_scaled):.2f}, {np.max(signal_part_scaled):.2f}]")
    print(f"包含 NaN: {np.isnan(signal_part_scaled).any()}")
    print(f"包含 Inf: {np.isinf(signal_part_scaled).any()}")

    print("\n划分数据集...")

    X_train_val, X_test, s_train_val, s_test, y_train_val, y_test = train_test_split(
        all_paths, all_signals, all_labels,
        test_size=test_size,
        random_state=random_state,
        stratify=all_labels,
    )

    X_train, X_val, s_train, s_val, y_train, y_val = train_test_split(
        X_train_val, s_train_val, y_train_val,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_val,
    )

    _compute_class_weight(y_train, fish_number)

    print(f"\n训练集: {len(X_train)} 样本")
    print(f"验证集: {len(X_val)} 样本")
    print(f"测试集: {len(X_test)} 样本")

    print("\n类别分布:")
    for i in range(fish_number):
        train_count = int(np.sum(y_train == i))
        val_count = int(np.sum(y_val == i))
        test_count = int(np.sum(y_test == i))
        print(f"  类别 {i}: 训练={train_count}, 验证={val_count}, 测试={test_count}")

    return (
        X_train, s_train, y_train,
        X_test, s_test, y_test,
        X_val, s_val, y_val,
    )


def _compute_class_weight(y_train: np.ndarray, fish_number: int):
    global class_weight

    classes, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)

    class_weight = np.ones(fish_number, dtype=np.float32)
    for cls, count in zip(classes, counts):
        if count > 0:
            class_weight[int(cls)] = total / (fish_number * count)

    class_weight = class_weight / np.mean(class_weight)
    class_weight = np.clip(class_weight, 0.3, 3.0)

    print(f"\n类别权重: {class_weight}")
    print(f"  最小权重: {np.min(class_weight):.4f}")
    print(f"  最大权重: {np.max(class_weight):.4f}")


def get_class_weight_tensor(fish_number: int):
    global class_weight
    if class_weight is None:
        return None
    return tf.constant(class_weight, dtype=tf.float32)


def get_class_weight_dict(fish_number: int) -> dict[int, float] | None:
    global class_weight
    if class_weight is None:
        return None
    return {i: float(class_weight[i]) for i in range(fish_number)}
