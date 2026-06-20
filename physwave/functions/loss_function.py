"""
Loss functions converted from PyTorch to TensorFlow 2.x.

Key conversions:
- F.log_softmax -> tf.nn.log_softmax
- .gather(1, ...) -> tf.gather_nd with batch indices
- .scatter_ for one_hot -> tf.one_hot
- .pow -> tf.pow
- .clamp -> tf.clip_by_value
"""

import tensorflow as tf


def focal_loss_single_branch(y_true, logits, gamma, alpha=None, label_smoothing=0.1):
    """
    Single-branch focal loss with label smoothing.

    Args:
        y_true: (B,) int64 labels
        logits: (B, num_classes) raw logits
        gamma: focal loss gamma parameter
        alpha: (num_classes,) per-class weight tensor, or None
        label_smoothing: smoothing factor
    Returns:
        (B,) per-sample loss
    """
    num_classes = tf.shape(logits)[-1]
    num_classes_f = tf.cast(num_classes, tf.float32)

    # Ensure float32 for numerical stability (AMP may pass float16)
    logits = tf.cast(logits, tf.float32)
    # Clamp logits to prevent extreme values causing NaN in log_softmax
    logits = tf.clip_by_value(logits, -30.0, 30.0)

    log_p = tf.nn.log_softmax(logits, axis=-1)

    y_true = tf.cast(y_true, tf.int64)

    # Label smoothing
    one_hot = tf.one_hot(y_true, depth=num_classes, dtype=tf.float32)
    smooth_target = (1.0 - label_smoothing) * one_hot + label_smoothing / num_classes_f

    # Gather log probability of the true class
    batch_size = tf.shape(y_true)[0]
    indices = tf.stack([tf.range(batch_size, dtype=tf.int64), y_true], axis=1)
    log_p_t = tf.gather_nd(log_p, indices)  # (B,)

    p_t = tf.clip_by_value(tf.exp(log_p_t), 1e-6, 1.0 - 1e-6)

    focal_weight = tf.clip_by_value(tf.pow(1.0 - p_t, gamma), 0.0, 10.0)

    # Cross-entropy with smoothed targets
    ce = -tf.reduce_sum(smooth_target * log_p, axis=-1)  # (B,)

    if alpha is not None:
        alpha_t = tf.gather(alpha, y_true)  # (B,)
    else:
        alpha_t = 1.0

    loss = alpha_t * focal_weight * ce
    # Replace any NaN/Inf with zero to prevent propagation
    loss = tf.where(tf.math.is_finite(loss), loss, tf.zeros_like(loss))
    return loss


class MBFLLoss(tf.keras.layers.Layer):
    """
    Multi-Branch Focal Loss.

    Combines focal losses from three classification paths, with
    adaptive gamma values based on the current masking ratios.
    """

    def __init__(
        self,
        masking_layer,
        num_classes: int = 6,
        gamma_base: float = 0.5,
        alpha=None,
        label_smoothing: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.masking_layer = masking_layer
        self.num_classes = num_classes
        self.gamma_base = gamma_base
        self.label_smoothing = label_smoothing

        if alpha is not None:
            self.alpha = tf.Variable(
                tf.clip_by_value(tf.cast(alpha, tf.float32), 0.0, 5.0),
                trainable=False, name="alpha",
            )
        else:
            self.alpha = None

    def call(self, logits_path1, logits_path2, logits_path3, targets):
        rho2 = self.masking_layer.current_rho2.numpy()
        rho3 = self.masking_layer.current_rho3.numpy()

        gamma2 = self.gamma_base + rho2
        gamma3 = self.gamma_base + rho3

        alpha_val = self.alpha if self.alpha is not None else None

        loss1 = focal_loss_single_branch(
            targets, logits_path1, self.gamma_base, alpha_val, self.label_smoothing
        )
        loss2 = focal_loss_single_branch(
            targets, logits_path2, gamma2, alpha_val, self.label_smoothing
        )
        loss3 = focal_loss_single_branch(
            targets, logits_path3, gamma3, alpha_val, self.label_smoothing
        )

        total = loss1 + loss2 + loss3
        return tf.reduce_mean(total)


def path1_accuracy(logits_path1, targets):
    """Compute accuracy for path1 logits."""
    preds = tf.argmax(logits_path1, axis=-1, output_type=tf.int64)
    targets = tf.cast(targets, tf.int64)
    return tf.reduce_mean(tf.cast(tf.equal(preds, targets), tf.float32)).numpy()
