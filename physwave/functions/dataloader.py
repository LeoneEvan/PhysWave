"""
Data loading pipeline converted from PyTorch Dataset/DataLoader to tf.data.Dataset.

OPTIMIZATION: All images are pre-loaded, cropped, and resized into memory once
at startup (~140MB for 28k 40x40x3 images). This eliminates the per-epoch
disk I/O bottleneck that made training extremely slow.

Augmentation (flip, brightness) is still applied on-the-fly per epoch.
"""

import math
import os

import cv2
import numpy as np
import tensorflow as tf


# ---- Dataset roots discovery (same logic as PyTorch version) ----
def _find_dataset_roots() -> list[str]:
    possible_roots = [
        "./dataset",
        "./Dataset",
        "../dataset",
        "/root/autodl-tmp/dataset",
        "/home/claude/dataset",
    ]
    existing = [r for r in possible_roots if os.path.exists(r)]
    return existing if existing else ["./dataset"]


_DATASET_ROOTS = _find_dataset_roots()


def _find_image(original_path: str) -> str | None:
    clean_path = original_path.replace("\\", "/")
    possible_suffixes = []

    if "didson_custom_extra" in clean_path.lower():
        part = clean_path.split("didson_custom_extra")[-1]
        possible_suffixes.append(f"didson_custom_extra{part}")
    if "DIDSON_dataset" in clean_path:
        part = clean_path.split("DIDSON_dataset")[-1]
        possible_suffixes.append(f"DIDSON_dataset{part}")

    filename = os.path.basename(clean_path)

    for root in _DATASET_ROOTS:
        for suffix in possible_suffixes:
            full_path = os.path.join(root, suffix.lstrip("/"))
            if os.path.exists(full_path):
                return full_path
        for dirpath, _, filenames in os.walk(root):
            if filename in filenames:
                return os.path.join(dirpath, filename)
    return None


def _augment_image(img: np.ndarray) -> np.ndarray:
    if np.random.random() > 0.5:
        img = cv2.flip(img, 1)
    if np.random.random() > 0.5:
        factor = np.random.uniform(0.8, 1.2)
        img = np.clip(img * factor, 0, 255).astype(np.uint8)
    return img


# =============================================================================
# Pre-caching: load all images into memory once
# =============================================================================
def precache_images(
    img_paths: np.ndarray,
    img_signals: np.ndarray,
    channels_first: bool = True,
) -> np.ndarray:
    """
    Load, crop, resize all images into a numpy array in memory.
    Returns: (N, C, 40, 40) or (N, 40, 40, C) float32 array, normalized to [0,1].

    This runs ONCE at startup and takes ~1-2 minutes for 28k images,
    but eliminates all disk I/O during training.
    """
    n = len(img_paths)
    if channels_first:
        all_images = np.zeros((n, 3, 40, 40), dtype=np.float32)
    else:
        all_images = np.zeros((n, 40, 40, 3), dtype=np.float32)

    loaded = 0
    failed = 0

    for i in range(n):
        path_str = img_paths[i] if isinstance(img_paths[i], str) else str(img_paths[i])
        feature_row = img_signals[i]

        target_file = _find_image(path_str)
        image = None
        if target_file and os.path.exists(target_file):
            image = cv2.imread(target_file)

        if image is None:
            crop_img = np.zeros((40, 40, 3), dtype=np.uint8)
            failed += 1
        else:
            x = int(math.floor(feature_row[0]))
            y = int(math.floor(feature_row[1]))
            w = int(math.ceil(feature_row[2]))
            h = int(math.ceil(feature_row[3]))

            img_h, img_w = image.shape[:2]
            x = max(0, min(x, img_w - 1))
            y = max(0, min(y, img_h - 1))
            w = max(1, min(w, img_w - x))
            h = max(1, min(h, img_h - y))

            crop_img = image[y: y + h, x: x + w]
            if crop_img.size == 0:
                crop_img = image

            crop_img = cv2.resize(crop_img, (40, 40), interpolation=cv2.INTER_CUBIC)
            loaded += 1

        img_array = crop_img.astype(np.float32) / 255.0

        if channels_first:
            img_array = np.transpose(img_array, (2, 0, 1))

        all_images[i] = img_array

        if (i + 1) % 5000 == 0:
            print(f"  预缓存进度: {i + 1}/{n} ({loaded} 成功, {failed} 失败)")

    print(f"  预缓存完成: {loaded} 成功, {failed} 失败, "
          f"内存占用 ~{all_images.nbytes / 1024 / 1024:.1f} MB")

    return all_images


# =============================================================================
# Dataset builders using pre-cached images
# =============================================================================
def build_dataloader(
    cached_images: np.ndarray,
    img_signals: np.ndarray,
    img_labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    augment: bool = False,
) -> tf.data.Dataset:
    """
    Build a tf.data.Dataset from pre-cached image arrays.
    Much faster than from_generator with per-sample disk I/O.
    """
    # Extract signal portion
    signals = img_signals[:, 5:305].astype(np.float32)
    labels = img_labels.astype(np.int64)

    if augment:
        # With augmentation: use generator for on-the-fly random transforms
        if len(cached_images.shape) == 4 and cached_images.shape[1] == 3:
            img_shape = (3, 40, 40)
            channels_first = True
        else:
            img_shape = (40, 40, 3)
            channels_first = False

        output_signature = (
            tf.TensorSpec(shape=img_shape, dtype=tf.float32),
            tf.TensorSpec(shape=(300,), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int64),
        )

        def aug_gen():
            indices = np.random.permutation(len(cached_images)) if shuffle else np.arange(len(cached_images))
            for i in indices:
                img = cached_images[i]
                if channels_first:
                    img_hwc = (np.transpose(img, (1, 2, 0)) * 255).astype(np.uint8)
                else:
                    img_hwc = (img * 255).astype(np.uint8)

                img_hwc = _augment_image(img_hwc)
                img_out = img_hwc.astype(np.float32) / 255.0

                if channels_first:
                    img_out = np.transpose(img_out, (2, 0, 1))

                yield img_out, signals[i], labels[i]

        dataset = tf.data.Dataset.from_generator(aug_gen, output_signature=output_signature)
        dataset = dataset.batch(batch_size, drop_remainder=False)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset
    else:
        # No augmentation: use from_tensor_slices (fastest possible)
        dataset = tf.data.Dataset.from_tensor_slices((cached_images, signals, labels))

        if shuffle:
            dataset = dataset.shuffle(buffer_size=min(len(cached_images), 10000))

        dataset = dataset.batch(batch_size, drop_remainder=False)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset


def build_weighted_dataloader(
    cached_images: np.ndarray,
    img_signals: np.ndarray,
    img_labels: np.ndarray,
    sample_weights: np.ndarray,
    batch_size: int = 32,
    augment: bool = False,
) -> tf.data.Dataset:
    """
    Build a weighted-sampling tf.data.Dataset from pre-cached images.
    Equivalent to PyTorch's WeightedRandomSampler.
    """
    signals = img_signals[:, 5:305].astype(np.float32)
    labels = img_labels.astype(np.int64)
    num_samples = len(cached_images)
    probs = sample_weights / sample_weights.sum()

    if len(cached_images.shape) == 4 and cached_images.shape[1] == 3:
        img_shape = (3, 40, 40)
        channels_first = True
    else:
        img_shape = (40, 40, 3)
        channels_first = False

    output_signature = (
        tf.TensorSpec(shape=img_shape, dtype=tf.float32),
        tf.TensorSpec(shape=(300,), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int64),
    )

    def weighted_gen():
        indices = np.random.choice(num_samples, size=num_samples, replace=True, p=probs)
        for i in indices:
            img = cached_images[i]
            if augment:
                if channels_first:
                    img_hwc = (np.transpose(img, (1, 2, 0)) * 255).astype(np.uint8)
                else:
                    img_hwc = (img * 255).astype(np.uint8)
                img_hwc = _augment_image(img_hwc)
                img = img_hwc.astype(np.float32) / 255.0
                if channels_first:
                    img = np.transpose(img, (2, 0, 1))

            yield img, signals[i], labels[i]

    dataset = tf.data.Dataset.from_generator(
        weighted_gen, output_signature=output_signature
    )

    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
