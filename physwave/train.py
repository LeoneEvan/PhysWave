"""
PhysWaveModel TensorFlow 2.x Training Script.

Converted from PyTorch. Key conversion points:
- torch.amp.autocast + GradScaler -> tf.keras.mixed_precision
- torch.optim.AdamW -> tf.keras.optimizers.AdamW
- SequentialLR (Warmup + CosineAnnealing) -> manual LR schedule via callback/function
- SWA (AveragedModel) -> manual EMA weight averaging
- WeightedRandomSampler -> custom weighted generator (see dataloader.py)
- train loop with GradientTape replaces PyTorch's backward() + step()
"""

import os
import copy
import math
import numpy as np
import tensorflow as tf

from collections import Counter

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

from model import PhysWaveModel, USE_CHANNELS_FIRST
from functions.split_data import split, get_class_weight_tensor, get_class_weight_dict
from functions.dataloader import build_dataloader, build_weighted_dataloader, precache_images
from functions.loss_function import MBFLLoss, path1_accuracy
from functions.plot import show_train_history, plot_confusion_matrix

# ========================= Hyperparameters =========================
SEED = 10
np.random.seed(SEED)
tf.random.set_seed(SEED)

FISH_NUMBER = 6
EPOCH = 350
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
GAMMA = 0.5
WARMUP_EPOCHS = 10
SWA_START_EPOCH = 220
MIXUP_ALPHA = 0.2
LABEL_SMOOTHING = 0.1
SAMPLER_TEMP = 0.5

CLASS_NAMES = ["Smbass", "Carp", "Walleye", "Sucker", "Lamprey", "Pike"]

DATA_PATHS = [
    "../dataset/smbass_output_1fish.csv",
    "../dataset/carp_output_1fish.csv",
    "../dataset/walleye_output_1fish.csv",
    "../dataset/sucker_output_1fish.csv",
    "../dataset/lamprey_output_1fish.csv",
    "../dataset/pike_output_1fish.csv",
]

# ========================= Device & AMP =========================
USE_GPU = len(tf.config.list_physical_devices("GPU")) > 0
USE_AMP = USE_GPU

if USE_AMP:
    # Enable mixed precision globally
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    print("AMP enabled: mixed_float16 policy")


# ========================= Learning Rate Schedule =========================
class WarmupCosineSchedule:
    """
    Warmup + Cosine Annealing learning rate schedule.
    Equivalent to PyTorch's SequentialLR(LinearLR + CosineAnnealingLR).
    """

    def __init__(self, base_lr, warmup_epochs, total_epochs, eta_min=1e-6,
                 steps_per_epoch=1):
        self.base_lr = base_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        self.steps_per_epoch = steps_per_epoch
        self.warmup_steps = warmup_epochs * steps_per_epoch
        self.total_steps = total_epochs * steps_per_epoch

    def __call__(self, step):
        if step < self.warmup_steps:
            # Linear warmup: from 0.1 * base_lr to base_lr
            warmup_factor = 0.1 + 0.9 * (step / max(self.warmup_steps, 1))
            return self.base_lr * warmup_factor
        else:
            # Cosine annealing
            cosine_step = step - self.warmup_steps
            cosine_total = self.total_steps - self.warmup_steps
            cosine_decay = 0.5 * (1 + math.cos(math.pi * cosine_step / max(cosine_total, 1)))
            return self.eta_min + (self.base_lr - self.eta_min) * cosine_decay

    def get_lr_for_epoch(self, epoch):
        """Get LR at the start of an epoch."""
        step = epoch * self.steps_per_epoch
        return self.__call__(step)


# ========================= Early Stopping =========================
class EarlyStopping:
    def __init__(self, patience=50, mode="max", verbose=True):
        self.patience = patience
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_weights = None

    def __call__(self, score, model):
        improved = False
        if self.best_score is None:
            improved = True
        elif self.mode == "min" and score < self.best_score:
            improved = True
        elif self.mode == "max" and score > self.best_score:
            improved = True

        if improved:
            self.best_score = score
            self.counter = 0
            self.best_weights = model.get_weights()
        else:
            self.counter += 1
            if self.verbose and self.counter % 5 == 0:
                print(f"  EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"Early stopping triggered (patience={self.patience})")

    def load_best(self, model):
        if self.best_weights is not None:
            model.set_weights(self.best_weights)


# ========================= SWA (Stochastic Weight Averaging) =========================
class SWAManager:
    """
    Manual SWA implementation: maintains a running average of model weights.
    Equivalent to PyTorch's torch.optim.swa_utils.AveragedModel.
    """

    def __init__(self):
        self.swa_weights = None
        self.n_averaged = 0

    def update(self, model):
        current_weights = model.get_weights()
        if self.swa_weights is None:
            self.swa_weights = [w.copy() for w in current_weights]
        else:
            for i in range(len(self.swa_weights)):
                self.swa_weights[i] = (
                    self.swa_weights[i] * self.n_averaged + current_weights[i]
                ) / (self.n_averaged + 1)
        self.n_averaged += 1

    def apply_to_model(self, model):
        if self.swa_weights is not None:
            model.set_weights(self.swa_weights)

    def update_bn(self, model, train_dataset):
        """
        Re-compute BatchNorm running statistics using training data.
        Equivalent to PyTorch's update_bn.
        """
        # Reset BN stats
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                # Reset moving mean/variance
                for var in layer.variables:
                    if "moving_mean" in var.name:
                        var.assign(tf.zeros_like(var))
                    elif "moving_variance" in var.name:
                        var.assign(tf.ones_like(var))

        # Run forward pass in training mode to update BN stats
        for images, signals, _ in train_dataset:
            _ = model((images, signals), training=True)


# ========================= Mixup =========================
def mixup_data(images, signals, labels, alpha=0.2):
    if alpha <= 0:
        return images, signals, labels, labels, 1.0

    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1.0 - lam)

    batch_size = tf.shape(images)[0]
    index = tf.random.shuffle(tf.range(batch_size))

    mixed_images = lam * images + (1.0 - lam) * tf.gather(images, index)
    mixed_signals = lam * signals + (1.0 - lam) * tf.gather(signals, index)

    labels_b = tf.gather(labels, index)

    return mixed_images, mixed_signals, labels, labels_b, lam


# ========================= Training Step =========================
@tf.function
def train_step(model, images, signals, labels, criterion, optimizer, mixup_alpha):
    """
    Single training step with GradientTape.
    AMP is handled automatically by the mixed_precision policy.
    """
    # Mixup (done outside tf.function for numpy compatibility)
    # Actually we handle mixup inside tf.function using tf ops

    lam = tf.constant(1.0)
    labels_a = labels
    labels_b = labels

    if mixup_alpha > 0:
        # Beta distribution sampling in TF
        lam_val = tf.random.stateless_uniform(
            [], seed=[SEED, tf.cast(tf.timestamp() * 1e6, tf.int32) % (2**31 - 1)],
            minval=0.0, maxval=1.0,
        )
        # Approximate beta distribution: use numpy in non-tf.function path
        # For simplicity, we pass lam from outside
        pass

    with tf.GradientTape() as tape:
        out1, out2, out3 = model((images, signals), training=True)

        # Cast logits to float32 for loss computation (important for AMP)
        out1 = tf.cast(out1, tf.float32)
        out2 = tf.cast(out2, tf.float32)
        out3 = tf.cast(out3, tf.float32)

        loss = criterion(out1, out2, out3, labels)

    # Check for NaN
    is_finite = tf.math.is_finite(loss)

    if is_finite:
        gradients = tape.gradient(loss, model.trainable_variables)
        # Gradient clipping (max_norm=0.5)
        gradients, _ = tf.clip_by_global_norm(gradients, 0.5)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    preds = tf.argmax(out1, axis=-1, output_type=tf.int64)
    correct = tf.reduce_sum(tf.cast(tf.equal(preds, tf.cast(labels, tf.int64)), tf.float32))

    return loss, correct, is_finite


def train_one_epoch(model, dataset, criterion, optimizer, mixup_alpha=0.2):
    """
    Train for one epoch.
    Mixup is done in eager mode (before tf.function) for numpy beta sampling.
    """
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0
    nan_count = 0

    for images, signals, labels in dataset:
        # Mixup in eager mode
        if mixup_alpha > 0:
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            lam = max(lam, 1.0 - lam)
            batch_size = tf.shape(images)[0].numpy()
            index = np.random.permutation(batch_size)

            mixed_images = lam * images + (1.0 - lam) * tf.gather(images, index)
            mixed_signals = lam * signals + (1.0 - lam) * tf.gather(signals, index)
            labels_a = labels
            labels_b = tf.gather(labels, index)
        else:
            mixed_images = images
            mixed_signals = signals
            labels_a = labels
            labels_b = labels
            lam = 1.0

        # Train step with mixup criterion
        with tf.GradientTape() as tape:
            out1, out2, out3 = model((mixed_images, mixed_signals), training=True)
            out1 = tf.cast(out1, tf.float32)
            out2 = tf.cast(out2, tf.float32)
            out3 = tf.cast(out3, tf.float32)

            loss_a = criterion(out1, out2, out3, labels_a)
            loss_b = criterion(out1, out2, out3, labels_b)
            loss = lam * loss_a + (1.0 - lam) * loss_b

        # Check NaN
        if not tf.math.is_finite(loss):
            nan_count += 1
            continue

        gradients = tape.gradient(loss, model.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 0.5)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        batch_size = tf.shape(labels)[0].numpy()
        total_loss += loss.numpy() * batch_size
        preds = tf.argmax(out1, axis=-1, output_type=tf.int64)
        total_correct += tf.reduce_sum(
            tf.cast(tf.equal(preds, tf.cast(labels, tf.int64)), tf.float32)
        ).numpy()
        total_samples += batch_size

    if nan_count > 0:
        print(f"  Warning: skipped {nan_count} NaN batches this epoch")

    avg_loss = total_loss / max(total_samples, 1)
    acc = total_correct / max(total_samples, 1)
    return avg_loss, acc


# ========================= Evaluation =========================
def evaluate(model, dataset, criterion):
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0
    nan_count = 0

    for images, signals, labels in dataset:
        out1, out2, out3 = model((images, signals), training=False)
        out1 = tf.cast(out1, tf.float32)
        out2 = tf.cast(out2, tf.float32)
        out3 = tf.cast(out3, tf.float32)

        loss = criterion(out1, out2, out3, labels)

        # Ensemble: 0.5 * path1 + 0.25 * path2 + 0.25 * path3
        ensemble_logits = 0.5 * out1 + 0.25 * out2 + 0.25 * out3

        batch_size = tf.shape(labels)[0].numpy()
        loss_val = loss.numpy()
        if np.isfinite(loss_val):
            total_loss += loss_val * batch_size
        else:
            nan_count += 1

        preds = tf.argmax(ensemble_logits, axis=-1, output_type=tf.int64)
        total_correct += tf.reduce_sum(
            tf.cast(tf.equal(preds, tf.cast(labels, tf.int64)), tf.float32)
        ).numpy()
        total_samples += batch_size

    if nan_count > 0:
        print(f"  Warning: {nan_count} NaN val loss batches (excluded from avg)")

    valid_samples = total_samples  # accuracy uses all samples
    avg_loss = total_loss / max(total_samples, 1)  # NaN batches contribute 0 to total_loss
    acc = total_correct / max(total_samples, 1)
    return avg_loss, acc


# ========================= Prediction =========================
def predict(model, dataset):
    all_preds = []
    all_labels = []

    for images, signals, labels in dataset:
        out1, out2, out3 = model((images, signals), training=False)
        out1 = tf.cast(out1, tf.float32)
        out2 = tf.cast(out2, tf.float32)
        out3 = tf.cast(out3, tf.float32)

        ensemble_logits = 0.5 * out1 + 0.25 * out2 + 0.25 * out3
        preds = tf.argmax(ensemble_logits, axis=-1).numpy()
        all_preds.append(preds)
        all_labels.append(labels.numpy())

    return np.concatenate(all_preds), np.concatenate(all_labels)


# ========================= Main =========================
def main():
    print(f"TensorFlow: {tf.__version__}")
    print(f"GPU available: {USE_GPU}")
    print(f"AMP: {USE_AMP}")

    if USE_GPU:
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPUs: {[g.name for g in gpus]}")

    print("\n" + "=" * 60)
    print("检查数据文件")
    print("=" * 60)
    files_exist = True
    for p in DATA_PATHS:
        if os.path.exists(p):
            print(f"  {p}")
        else:
            print(f"  Missing: {p}")
            files_exist = False
    if not files_exist:
        print("\n数据文件缺失!")
        return

    print("\n" + "=" * 60)
    print("加载和分割数据")
    print("=" * 60)

    (
        train_paths, train_signals, train_labels,
        test_paths, test_signals, test_labels,
        val_paths, val_signals, val_labels,
    ) = split(DATA_PATHS, FISH_NUMBER)

    print(f"\n训练集分布: {Counter(train_labels.tolist())}")
    print(f"验证集分布: {Counter(val_labels.tolist())}")
    print(f"测试集分布: {Counter(test_labels.tolist())}")

    print("\n" + "=" * 60)
    print("创建 tf.data.Dataset")
    print("=" * 60)

    # Compute sample weights for weighted sampling (same as PyTorch version)
    class_counts = Counter(train_labels.tolist())
    sample_weights = np.array([
        (1.0 / class_counts[int(label)]) ** SAMPLER_TEMP
        for label in train_labels
    ], dtype=np.float64)

    # Pre-cache all images into memory (runs once, ~1-2 min)
    print("\n预缓存训练集图片...")
    train_images = precache_images(train_paths, train_signals,
                                   channels_first=USE_CHANNELS_FIRST)
    print("预缓存验证集图片...")
    val_images = precache_images(val_paths, val_signals,
                                 channels_first=USE_CHANNELS_FIRST)
    print("预缓存测试集图片...")
    test_images = precache_images(test_paths, test_signals,
                                  channels_first=USE_CHANNELS_FIRST)

    # Build val/test datasets once (no augmentation, no re-creation needed)
    val_dataset = build_dataloader(
        val_images, val_signals, val_labels,
        batch_size=BATCH_SIZE, shuffle=False, augment=False,
    )
    test_dataset = build_dataloader(
        test_images, test_signals, test_labels,
        batch_size=BATCH_SIZE, shuffle=False, augment=False,
    )

    # Batch counts via arithmetic (no iteration needed)
    train_batches = math.ceil(len(train_labels) / BATCH_SIZE)
    val_batches = math.ceil(len(val_labels) / BATCH_SIZE)
    test_batches = math.ceil(len(test_labels) / BATCH_SIZE)
    print(f"\n训练批次数: {train_batches}")
    print(f"验证批次数: {val_batches}")
    print(f"测试批次数: {test_batches}")

    print("\n" + "=" * 60)
    print("构建 PhysWave 模型")
    print("=" * 60)

    model = PhysWaveModel(visual_dim=512, signal_dim=300, num_classes=FISH_NUMBER)

    # Build model by running a dummy forward pass
    if USE_CHANNELS_FIRST:
        dummy_img = tf.zeros([1, 3, 40, 40])
    else:
        dummy_img = tf.zeros([1, 40, 40, 3])
    dummy_sig = tf.zeros([1, 300])
    _ = model((dummy_img, dummy_sig), training=False)

    total_params = model.count_params()
    print(f"总参数量: {total_params:,}")

    print("\n" + "=" * 60)
    print("编译模型")
    print("=" * 60)

    alpha = get_class_weight_tensor(FISH_NUMBER)
    if alpha is not None:
        print(f"类别权重 (alpha): {alpha.numpy()}")

    criterion = MBFLLoss(
        masking_layer=model.masking,
        num_classes=FISH_NUMBER,
        gamma_base=GAMMA,
        alpha=alpha,
        label_smoothing=LABEL_SMOOTHING,
    )

    # LR schedule
    lr_schedule = WarmupCosineSchedule(
        base_lr=LEARNING_RATE,
        warmup_epochs=WARMUP_EPOCHS,
        total_epochs=EPOCH,
        eta_min=1e-6,
    )

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=LEARNING_RATE,
        weight_decay=5e-4,
        epsilon=1e-8,  # PyTorch default; TF default is 1e-7
    )

    early_stopping = EarlyStopping(patience=50, mode="max", verbose=True)
    swa = SWAManager()
    swa_started = False

    print(f"Optimizer: AdamW (lr={LEARNING_RATE}, weight_decay=5e-4)")
    print(f"Scheduler: Warmup({WARMUP_EPOCHS}ep) + CosineAnnealing + SWA(ep>={SWA_START_EPOCH})")
    print(f"Loss: MBFL (gamma_base={GAMMA}, label_smoothing={LABEL_SMOOTHING})")
    print(f"Regularization: Mixup(alpha={MIXUP_ALPHA}) + SpatialDropout2D + SpecAugment")
    print(f"Inference: 3-path weighted ensemble (0.5/0.25/0.25)")

    print("\n" + "=" * 60)
    print("单步测试")
    print("=" * 60)

    try:
        # Create a small temp dataset for testing
        test_ds_tmp = build_dataloader(
            train_images[:BATCH_SIZE], train_signals[:BATCH_SIZE], train_labels[:BATCH_SIZE],
            batch_size=BATCH_SIZE, shuffle=False, augment=False,
        )
        for sample_img, sample_sig, sample_lbl in test_ds_tmp.take(1):
            pass

        print(f"Image shape: {sample_img.shape}")
        print(f"Signal shape: {sample_sig.shape}")
        print(f"Label shape: {sample_lbl.shape}")

        o1, o2, o3 = model((sample_img, sample_sig), training=True)
        o1 = tf.cast(o1, tf.float32)
        o2 = tf.cast(o2, tf.float32)
        o3 = tf.cast(o3, tf.float32)
        print(f"Path1 output shape: {o1.shape}")
        print(f"Path1 output range: [{tf.reduce_min(o1).numpy():.4f}, {tf.reduce_max(o1).numpy():.4f}]")

        loss_val = criterion(o1, o2, o3, sample_lbl)
        print(f"Loss: {loss_val.numpy():.4f}")

        if tf.math.is_finite(loss_val):
            print("Single step test passed!")
        else:
            print("Loss is NaN/Inf!")
            return
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)
    print(f"Max Epochs: {EPOCH}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")

    history = {"loss": [], "val_loss": [], "path1_acc": [], "val_path1_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, EPOCH + 1):
        # Update learning rate
        new_lr = lr_schedule.get_lr_for_epoch(epoch - 1)
        optimizer.learning_rate.assign(new_lr)

        # Re-create weighted train dataset each epoch (new random sampling, but from memory)
        train_dataset = build_weighted_dataloader(
            train_images, train_signals, train_labels,
            sample_weights=sample_weights,
            batch_size=BATCH_SIZE, augment=True,
        )

        train_loss, train_acc = train_one_epoch(
            model, train_dataset, criterion, optimizer,
            mixup_alpha=MIXUP_ALPHA,
        )
        val_loss, val_acc = evaluate(model, val_dataset, criterion)

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["path1_acc"].append(train_acc)
        history["val_path1_acc"].append(val_acc)

        # SWA
        if epoch >= SWA_START_EPOCH:
            swa.update(model)
            if not swa_started:
                swa_started = True
                print(f"  SWA started at Epoch {epoch}")

        early_stopping(val_acc, model)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save_weights("best_model_weights.weights.h5")

        lr_now = optimizer.learning_rate.numpy()
        print(
            f"Epoch {epoch}/{EPOCH}  "
            f"Loss: {train_loss:.4f}  Val Loss: {val_loss:.4f}  "
            f"Acc: {train_acc:.4f}  Val Acc: {val_acc:.4f}  "
            f"LR: {lr_now:.2e}"
        )

        if early_stopping.early_stop:
            break

    print("\n" + "=" * 60)
    print("训练总结")
    print("=" * 60)
    print(f"实际训练轮数: {len(history['loss'])}")
    print(f"最终 Loss: {history['loss'][-1]:.4f}")
    print(f"最终 Val Loss: {history['val_loss'][-1]:.4f}")
    print(f"最佳 Val Loss: {min(history['val_loss']):.4f}")
    print(f"最佳 Val Accuracy: {best_val_acc:.4f}")

    show_train_history(history, "loss", "val_loss", save_path="loss_history.png")
    show_train_history(history, "path1_acc", "val_path1_acc", save_path="accuracy_history.png")

    print("\n" + "=" * 60)
    print("评估模型")
    print("=" * 60)

    # Evaluate EarlyStopping best model
    early_stopping.load_best(model)
    y_pred_best, y_true = predict(model, test_dataset)
    acc_best = accuracy_score(y_true, y_pred_best)
    print(f"EarlyStopping Best Model Acc: {acc_best * 100:.2f}%")

    if swa_started:
        print("Applying SWA weights and updating BN statistics...")
        swa.apply_to_model(model)

        # Re-create train dataset for BN update (from cached images, no augment)
        bn_dataset = build_dataloader(
            train_images, train_signals, train_labels,
            batch_size=BATCH_SIZE, shuffle=False, augment=False,
        )
        swa.update_bn(model, bn_dataset)

        y_pred_swa, _ = predict(model, test_dataset)
        acc_swa = accuracy_score(y_true, y_pred_swa)
        print(f"SWA Model Acc: {acc_swa * 100:.2f}%")

        if acc_swa > acc_best:
            print("Using SWA model (better)")
            y_pred = y_pred_swa
        else:
            print("Using EarlyStopping Best model (better)")
            y_pred = y_pred_best
            early_stopping.load_best(model)
    else:
        y_pred = y_pred_best

    print("\n" + "=" * 60)
    print("评估指标")
    print("=" * 60)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    print(f"Accuracy:          {acc * 100:.2f}%")
    print(f"Precision (macro): {prec * 100:.2f}%")
    print(f"Recall (macro):    {rec * 100:.2f}%")
    print(f"Macro-F1:          {f1 * 100:.2f}%")
    print(f"Balanced Accuracy: {bal_acc * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(
        cm, title="PhysWave Confusion Matrix",
        labels=CLASS_NAMES, save_path="confusion_matrix.png",
    )

    print("\nSaving model weights...")
    model.save_weights("PhysWave_final_weights.weights.h5")
    print("Model weights saved!")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
