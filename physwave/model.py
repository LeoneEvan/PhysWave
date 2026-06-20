"""
PhysWaveModel - TensorFlow 2.x version.

Conversion notes:
- PyTorch uses NCHW (channels_first) by default. We use data_format='channels_first'
  in Conv2D/BatchNorm/Pooling layers to keep logic aligned and minimize reshape.
  If running on CPU-only (no cuDNN), set USE_CHANNELS_FIRST = False below
  and the model will handle NHWC automatically.
- torch.stft -> tf.signal.stft (returns complex tensor, output shape differs)
- F.conv2d with groups=C -> tf.nn.depthwise_conv2d (filter shape transposed)
- nn.AdaptiveAvgPool2d(1) -> tf.keras.layers.GlobalAveragePooling2D
"""

import math
import numpy as np
import tensorflow as tf

from layers import CrossModalFusion, MaskingStrategy, FeatureMining

# Set to False if running on CPU without cuDNN (channels_first requires cuDNN for Conv2D)
USE_CHANNELS_FIRST = True
DATA_FORMAT = "channels_first" if USE_CHANNELS_FIRST else "channels_last"
BN_AXIS = 1 if USE_CHANNELS_FIRST else -1

# --- PyTorch-matching defaults ---
# PyTorch BatchNorm uses momentum=0.1 meaning: running = 0.9*running + 0.1*batch
# TF uses the opposite convention: momentum=0.9 means the same thing
BN_MOMENTUM = 0.9  # equivalent to PyTorch's 0.1

# PyTorch Conv2d/Linear uses kaiming_uniform by default
# We use VarianceScaling(scale=2, fan_in, uniform) to match
KAIMING_INIT = tf.keras.initializers.VarianceScaling(
    scale=2.0, mode="fan_in", distribution="uniform"
)


# =============================================================================
# Haar Discrete Wavelet Transform (2D)
# =============================================================================
class HaarDWT2D(tf.keras.layers.Layer):
    """
    Fixed (non-trainable) Haar wavelet decomposition via depthwise convolution.

    PyTorch version uses F.conv2d with groups=in_channels.
    TF equivalent: tf.nn.depthwise_conv2d.

    PyTorch kernel shape: (out_channels, in_channels/groups, kH, kW)
      -> for groups=C, each filter is (1, kH, kW), repeated C times: (4*C, 1, 2, 2)
    TF depthwise kernel shape: (kH, kW, in_channels, channel_multiplier)
      -> (2, 2, C, 4) since we produce 4 sub-bands per input channel.
    """

    def __init__(self, in_channels: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.in_channels = in_channels

    def build(self, input_shape):
        # Haar wavelet filter bank
        ll = np.array([[1.0,  1.0], [1.0,  1.0]]) * 0.5
        lh = np.array([[-1.0, -1.0], [1.0,  1.0]]) * 0.5
        hl = np.array([[-1.0,  1.0], [-1.0,  1.0]]) * 0.5
        hh = np.array([[1.0, -1.0], [-1.0,  1.0]]) * 0.5

        # Stack: (4, 2, 2) -> reshape to (2, 2, 1, 4) -> tile across channels
        filters = np.stack([ll, lh, hl, hh], axis=-1)  # (2, 2, 4)
        filters = filters.reshape(2, 2, 1, 4)
        # Tile across in_channels: (2, 2, in_channels, 4)
        filters = np.tile(filters, (1, 1, self.in_channels, 1))

        self.haar_kernel = self.add_weight(
            name="haar_kernel",
            shape=(2, 2, self.in_channels, 4),
            initializer=tf.constant_initializer(filters),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, x):
        # x: (B, C, H, W) if channels_first
        if USE_CHANNELS_FIRST:
            # tf.nn.depthwise_conv2d requires NHWC, so transpose
            x = tf.transpose(x, [0, 2, 3, 1])  # -> (B, H, W, C)

        out = tf.nn.depthwise_conv2d(
            x, self.haar_kernel, strides=[1, 2, 2, 1], padding="VALID",
            data_format="NHWC",
        )
        # out: (B, H/2, W/2, C*4)

        if USE_CHANNELS_FIRST:
            out = tf.transpose(out, [0, 3, 1, 2])  # -> (B, C*4, H/2, W/2)

        return out

    def get_config(self):
        config = super().get_config()
        config.update({"in_channels": self.in_channels})
        return config


# =============================================================================
# Squeeze-and-Excitation Block
# =============================================================================
class SEBlock(tf.keras.layers.Layer):
    def __init__(self, channels: int, reduction: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.reduction = reduction
        mid_channels = max(channels // reduction, 4)

        self.gap = tf.keras.layers.GlobalAveragePooling2D(data_format=DATA_FORMAT)
        self.fc1 = tf.keras.layers.Dense(mid_channels, use_bias=False, activation="relu",
                                         kernel_initializer=KAIMING_INIT)
        self.fc2 = tf.keras.layers.Dense(channels, use_bias=False, activation="sigmoid",
                                         kernel_initializer=KAIMING_INIT)

    def call(self, x):
        scale = self.gap(x)                    # (B, C)
        scale = self.fc1(scale)
        scale = self.fc2(scale)                # (B, C)
        if USE_CHANNELS_FIRST:
            scale = tf.reshape(scale, [-1, self.channels, 1, 1])
        else:
            scale = tf.reshape(scale, [-1, 1, 1, self.channels])
        return x * scale

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels, "reduction": self.reduction})
        return config


# =============================================================================
# Visual DWA-Net (Image Branch)
# =============================================================================
class VisualDWANet(tf.keras.layers.Layer):
    def __init__(self, output_dim: int = 512, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim

        self.dwt = HaarDWT2D(in_channels=3)
        self.se = SEBlock(channels=12, reduction=4)

        # CNN layers - using channels_first to match PyTorch
        self.conv1 = tf.keras.layers.Conv2D(
            64, 3, strides=1, padding="same", use_bias=False,
            data_format=DATA_FORMAT, kernel_initializer=KAIMING_INIT)
        self.bn1 = tf.keras.layers.BatchNormalization(axis=BN_AXIS, momentum=BN_MOMENTUM)
        self.act1 = tf.keras.layers.LeakyReLU(negative_slope=0.1)
        self.drop1 = tf.keras.layers.SpatialDropout2D(0.1, data_format=DATA_FORMAT)

        self.conv2 = tf.keras.layers.Conv2D(
            128, 3, strides=2, padding="same", use_bias=False,
            data_format=DATA_FORMAT, kernel_initializer=KAIMING_INIT)
        self.bn2 = tf.keras.layers.BatchNormalization(axis=BN_AXIS, momentum=BN_MOMENTUM)
        self.act2 = tf.keras.layers.LeakyReLU(negative_slope=0.1)
        self.drop2 = tf.keras.layers.SpatialDropout2D(0.15, data_format=DATA_FORMAT)

        self.conv3 = tf.keras.layers.Conv2D(
            256, 3, strides=2, padding="same", use_bias=False,
            data_format=DATA_FORMAT, kernel_initializer=KAIMING_INIT)
        self.bn3 = tf.keras.layers.BatchNormalization(axis=BN_AXIS, momentum=BN_MOMENTUM)
        self.act3 = tf.keras.layers.LeakyReLU(negative_slope=0.1)
        self.drop3 = tf.keras.layers.SpatialDropout2D(0.2, data_format=DATA_FORMAT)

        self.pool = tf.keras.layers.GlobalAveragePooling2D(data_format=DATA_FORMAT)
        self.fc_drop = tf.keras.layers.Dropout(0.3)
        self.fc = tf.keras.layers.Dense(output_dim, kernel_initializer=KAIMING_INIT)

    def call(self, image, training=None):
        x = self.dwt(image)
        x = self.se(x)

        x = self.drop1(self.act1(self.bn1(self.conv1(x), training=training)),
                       training=training)
        x = self.drop2(self.act2(self.bn2(self.conv2(x), training=training)),
                       training=training)
        x = self.drop3(self.act3(self.bn3(self.conv3(x), training=training)),
                       training=training)

        x = self.pool(x)
        x = self.fc_drop(x, training=training)
        x = self.fc(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"output_dim": self.output_dim})
        return config


# =============================================================================
# Signal Time-Frequency Network (Signal Branch)
# =============================================================================
class SignalTFNet(tf.keras.layers.Layer):
    """
    Converts 1-D signal to a spectrogram via STFT, then processes with a CNN.

    Key conversion from PyTorch:
    - torch.stft(signal, n_fft, hop_length, ..., return_complex=True)
      returns shape (B, freq_bins, time_frames) as complex tensor.
    - tf.signal.stft(signal, frame_length, frame_step, fft_length)
      returns shape (B, time_frames, freq_bins) as complex tensor.
      -> We transpose to (B, freq_bins, time_frames) to match PyTorch.
    - center=False in PyTorch means no padding. TF's tf.signal.stft also
      does no padding by default, so the behavior matches.
    """

    def __init__(self, input_len: int = 300, output_dim: int = 300, **kwargs):
        super().__init__(**kwargs)
        self.input_len = input_len
        self.output_dim = output_dim

        self.n_fft = 32
        self.hop_length = 8

        self.freq_bins = self.n_fft // 2 + 1  # 17
        self.time_frames = (input_len - self.n_fft) // self.hop_length + 1  # 34

        # CNN on spectrogram (channels_first: input is (B, 1, freq, time))
        self.conv1 = tf.keras.layers.Conv2D(
            32, 3, strides=1, padding="same", use_bias=False,
            data_format=DATA_FORMAT, kernel_initializer=KAIMING_INIT)
        self.bn1 = tf.keras.layers.BatchNormalization(axis=BN_AXIS, momentum=BN_MOMENTUM)
        self.act1 = tf.keras.layers.ReLU()
        self.maxpool1 = tf.keras.layers.MaxPooling2D(2, 2, data_format=DATA_FORMAT)
        self.drop1 = tf.keras.layers.SpatialDropout2D(0.1, data_format=DATA_FORMAT)

        self.conv2 = tf.keras.layers.Conv2D(
            64, 3, strides=1, padding="same", use_bias=False,
            data_format=DATA_FORMAT, kernel_initializer=KAIMING_INIT)
        self.bn2 = tf.keras.layers.BatchNormalization(axis=BN_AXIS, momentum=BN_MOMENTUM)
        self.act2 = tf.keras.layers.ReLU()
        self.maxpool2 = tf.keras.layers.MaxPooling2D(2, 2, data_format=DATA_FORMAT)
        self.drop2 = tf.keras.layers.SpatialDropout2D(0.15, data_format=DATA_FORMAT)

        self.conv3 = tf.keras.layers.Conv2D(
            128, 3, strides=1, padding="same", use_bias=False,
            data_format=DATA_FORMAT, kernel_initializer=KAIMING_INIT)
        self.bn3 = tf.keras.layers.BatchNormalization(axis=BN_AXIS, momentum=BN_MOMENTUM)
        self.act3 = tf.keras.layers.ReLU()
        self.maxpool3 = tf.keras.layers.MaxPooling2D(2, 2, data_format=DATA_FORMAT)
        self.drop3 = tf.keras.layers.SpatialDropout2D(0.2, data_format=DATA_FORMAT)

        # Compute flat dim
        self._flat_dim = self._get_flat_dim()
        self.fc_drop = tf.keras.layers.Dropout(0.3)
        self.fc = tf.keras.layers.Dense(output_dim, kernel_initializer=KAIMING_INIT)

    def _get_flat_dim(self) -> int:
        """Run a dummy tensor through the CNN to determine flattened output size."""
        if USE_CHANNELS_FIRST:
            dummy = tf.zeros([1, 1, self.freq_bins, self.time_frames])
        else:
            dummy = tf.zeros([1, self.freq_bins, self.time_frames, 1])

        x = self.maxpool1(self.act1(self.bn1(self.conv1(dummy), training=False)))
        x = self.maxpool2(self.act2(self.bn2(self.conv2(x), training=False)))
        x = self.maxpool3(self.act3(self.bn3(self.conv3(x), training=False)))
        return int(tf.reduce_prod(x.shape[1:]))

    def _spec_augment(self, spec, training=None):
        """SpecAugment: random frequency and time masking during training."""
        if not training:
            return spec

        shape = tf.shape(spec)
        if USE_CHANNELS_FIRST:
            # spec: (B, 1, F, T)
            F_dim = shape[2]
            T_dim = shape[3]
        else:
            # spec: (B, F, T, 1)
            F_dim = shape[1]
            T_dim = shape[2]

        # Frequency mask
        f_mask_width = tf.random.uniform([], 1, tf.minimum(4, F_dim // 2), dtype=tf.int32)
        f_start = tf.random.uniform([], 0, F_dim - f_mask_width, dtype=tf.int32)

        # Time mask
        t_mask_width = tf.random.uniform([], 1, tf.minimum(5, T_dim // 2), dtype=tf.int32)
        t_start = tf.random.uniform([], 0, T_dim - t_mask_width, dtype=tf.int32)

        if USE_CHANNELS_FIRST:
            # Create masks for (B, 1, F, T)
            f_mask = tf.ones_like(spec)
            f_indices = tf.range(F_dim)
            f_zero = tf.cast(
                tf.logical_or(f_indices < f_start, f_indices >= f_start + f_mask_width),
                spec.dtype,
            )
            f_zero = tf.reshape(f_zero, [1, 1, -1, 1])
            spec = spec * f_zero

            t_indices = tf.range(T_dim)
            t_zero = tf.cast(
                tf.logical_or(t_indices < t_start, t_indices >= t_start + t_mask_width),
                spec.dtype,
            )
            t_zero = tf.reshape(t_zero, [1, 1, 1, -1])
            spec = spec * t_zero
        else:
            f_indices = tf.range(F_dim)
            f_zero = tf.cast(
                tf.logical_or(f_indices < f_start, f_indices >= f_start + f_mask_width),
                spec.dtype,
            )
            f_zero = tf.reshape(f_zero, [1, -1, 1, 1])
            spec = spec * f_zero

            t_indices = tf.range(T_dim)
            t_zero = tf.cast(
                tf.logical_or(t_indices < t_start, t_indices >= t_start + t_mask_width),
                spec.dtype,
            )
            t_zero = tf.reshape(t_zero, [1, 1, -1, 1])
            spec = spec * t_zero

        return spec

    def call(self, signal, training=None):
        """
        signal: (B, 300) float tensor
        """
        # STFT requires float32/64, but AMP may pass float16 — cast explicitly
        signal = tf.cast(signal, tf.float32)

        # tf.signal.stft: output shape (B, time_frames, freq_bins) complex64
        spec = tf.signal.stft(
            signal,
            frame_length=self.n_fft,
            frame_step=self.hop_length,
            fft_length=self.n_fft,
            window_fn=lambda frame_length, dtype: tf.signal.hann_window(frame_length, dtype=dtype),
            pad_end=False,
        )
        # spec shape: (B, time_frames, freq_bins) — note: transposed vs PyTorch!

        magnitude = tf.abs(spec)  # (B, T, F)
        # Transpose to (B, F, T) to match PyTorch's (B, freq_bins, time_frames)
        magnitude = tf.transpose(magnitude, [0, 2, 1])  # (B, F, T)
        magnitude = tf.math.log1p(magnitude)

        # Add channel dimension
        if USE_CHANNELS_FIRST:
            magnitude = tf.expand_dims(magnitude, 1)  # (B, 1, F, T)
        else:
            magnitude = tf.expand_dims(magnitude, -1)  # (B, F, T, 1)

        magnitude = self._spec_augment(magnitude, training=training)

        x = self.drop1(self.maxpool1(self.act1(self.bn1(self.conv1(magnitude),
                        training=training))), training=training)
        x = self.drop2(self.maxpool2(self.act2(self.bn2(self.conv2(x),
                        training=training))), training=training)
        x = self.drop3(self.maxpool3(self.act3(self.bn3(self.conv3(x),
                        training=training))), training=training)

        x = tf.reshape(x, [tf.shape(x)[0], -1])
        x = self.fc_drop(x, training=training)
        x = self.fc(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"input_len": self.input_len, "output_dim": self.output_dim})
        return config


# =============================================================================
# Full PhysWave Model
# =============================================================================
class PhysWaveModel(tf.keras.Model):
    def __init__(self, visual_dim: int = 512, signal_dim: int = 300,
                 num_classes: int = 6, **kwargs):
        super().__init__(**kwargs)
        self.visual_dim = visual_dim
        self.signal_dim = signal_dim
        self.num_classes = num_classes
        self.merged_dim = visual_dim + signal_dim

        self.visual_net = VisualDWANet(output_dim=visual_dim)
        self.signal_net = SignalTFNet(input_len=signal_dim, output_dim=signal_dim)

        self.fusion = CrossModalFusion(
            visual_dim=visual_dim, signal_dim=signal_dim, dropout=0.2
        )

        self.bn_merged = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM)
        self.dropout_merged = tf.keras.layers.Dropout(0.3)

        self.masking = MaskingStrategy()

        self.feature_mining = FeatureMining(
            input_dim=self.merged_dim, num_classes=num_classes
        )

    def call(self, inputs, training=None):
        """
        inputs: tuple of (image, signal)
          image: (B, C, H, W) if channels_first, or (B, H, W, C) if channels_last
          signal: (B, 300)
        Returns: (out1, out2, out3) logits from the three classifier paths
        """
        image, signal = inputs

        visual_feat = self.visual_net(image, training=training)
        signal_feat = self.signal_net(signal, training=training)

        att_visual, att_signal = self.fusion(visual_feat, signal_feat, training=training)

        merged = tf.concat([att_visual, att_signal], axis=-1)
        merged = self.bn_merged(merged, training=training)
        merged = self.dropout_merged(merged, training=training)

        mask_result1, mask_result2 = self.masking(merged, training=training)

        # Feature mining with 3 paths
        out1 = self.feature_mining.path1(merged, training=training)
        if training:
            out2 = self.feature_mining.path2(mask_result1, training=training)
            out3 = self.feature_mining.path3(mask_result2, training=training)
        else:
            out2 = self.feature_mining.path2(merged, training=training)
            out3 = self.feature_mining.path3(merged, training=training)

        return out1, out2, out3

    def get_config(self):
        config = super().get_config()
        config.update({
            "visual_dim": self.visual_dim,
            "signal_dim": self.signal_dim,
            "num_classes": self.num_classes,
        })
        return config
