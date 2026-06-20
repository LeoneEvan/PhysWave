"""
Cross-Modal Fusion layers converted from PyTorch to TensorFlow 2.x.

Key differences:
- nn.Module -> tf.keras.layers.Layer
- nn.Linear -> tf.keras.layers.Dense
- nn.Parameter -> self.add_weight(...)
- nn.LayerNorm -> tf.keras.layers.LayerNormalization
- nn.Dropout -> tf.keras.layers.Dropout
- torch.matmul -> tf.matmul
- torch.softmax -> tf.nn.softmax
"""

import math
import tensorflow as tf

# PyTorch nn.Linear default: kaiming_uniform(fan_in, a=sqrt(5))
_KAIMING = tf.keras.initializers.VarianceScaling(
    scale=2.0, mode="fan_in", distribution="uniform"
)


class SelfAttention(tf.keras.layers.Layer):
    def __init__(self, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.dim = dim
        self.query = tf.keras.layers.Dense(dim, kernel_initializer=_KAIMING)
        self.key = tf.keras.layers.Dense(dim, kernel_initializer=_KAIMING)
        self.value = tf.keras.layers.Dense(dim, kernel_initializer=_KAIMING)
        self.scale = math.sqrt(float(dim))

    def call(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        # Element-wise attention (same as PyTorch version: q * k, not matmul)
        scores = tf.nn.softmax(q * k / self.scale, axis=-1)
        output = scores * v
        return output

    def get_config(self):
        config = super().get_config()
        config.update({"dim": self.dim})
        return config


class CrossModalFusion(tf.keras.layers.Layer):
    def __init__(self, visual_dim: int = 512, signal_dim: int = 300,
                 dropout: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.visual_dim = visual_dim
        self.signal_dim = signal_dim
        self._dropout_rate = dropout

        self.self_attn_v = SelfAttention(visual_dim)
        self.self_attn_s = SelfAttention(signal_dim)

        self.self_attn_v_post = SelfAttention(visual_dim)
        self.self_attn_s_post = SelfAttention(signal_dim)

        self.ln_v = tf.keras.layers.LayerNormalization()
        self.ln_s = tf.keras.layers.LayerNormalization()
        self.dropout = tf.keras.layers.Dropout(dropout)

    def build(self, input_shape):
        # PyTorch uses xavier_uniform_ with gain=0.5
        # GlorotUniform is xavier with gain=1.0, so we scale the limit by 0.5
        # xavier_uniform limit = gain * sqrt(6 / (fan_in + fan_out))
        import math
        limit_v = 0.5 * math.sqrt(6.0 / (self.signal_dim + self.visual_dim))
        limit_s = 0.5 * math.sqrt(6.0 / (self.visual_dim + self.signal_dim))

        self.W_v = self.add_weight(
            name="W_v",
            shape=(self.signal_dim, self.visual_dim),
            initializer=tf.keras.initializers.RandomUniform(-limit_v, limit_v),
            trainable=True,
        )
        self.W_s = self.add_weight(
            name="W_s",
            shape=(self.visual_dim, self.signal_dim),
            initializer=tf.keras.initializers.RandomUniform(-limit_s, limit_s),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, visual, signal, training=None):
        V = self.self_attn_v(visual)
        S = self.self_attn_s(signal)

        scale_v = math.sqrt(float(self.visual_dim))
        scale_s = math.sqrt(float(self.signal_dim))

        # Cross-modal interaction matrices
        # V: (B, visual_dim), S: (B, signal_dim)
        V_expanded = tf.expand_dims(V, 2)       # (B, visual_dim, 1)
        S_expanded = tf.expand_dims(S, 1)        # (B, 1, signal_dim)
        R_VS = tf.tanh(V_expanded * S_expanded / scale_v)  # (B, visual_dim, signal_dim)

        S_expanded_2 = tf.expand_dims(S, 2)     # (B, signal_dim, 1)
        V_expanded_2 = tf.expand_dims(V, 1)     # (B, 1, visual_dim)
        R_SV = tf.tanh(S_expanded_2 * V_expanded_2 / scale_s)  # (B, signal_dim, visual_dim)

        # Mean over dim=1 of R_VS: (B, signal_dim)
        R_VS_mean = tf.reduce_mean(R_VS, axis=1)  # (B, signal_dim)
        # Cast W_v to match input dtype (AMP may pass float16)
        h_v = tf.matmul(R_VS_mean, tf.cast(self.W_v, R_VS_mean.dtype))  # (B, visual_dim)

        R_SV_mean = tf.reduce_mean(R_SV, axis=1)  # (B, visual_dim)
        h_s = tf.matmul(R_SV_mean, tf.cast(self.W_s, R_SV_mean.dtype))  # (B, signal_dim)

        h_v = self.self_attn_v_post(h_v)
        h_s = self.self_attn_s_post(h_s)

        h_v = self.dropout(h_v, training=training)
        h_s = self.dropout(h_s, training=training)

        out_visual = self.ln_v(visual + h_v)
        out_signal = self.ln_s(signal + h_s)

        return out_visual, out_signal

    def get_config(self):
        config = super().get_config()
        config.update({
            "visual_dim": self.visual_dim,
            "signal_dim": self.signal_dim,
            "dropout": self._dropout_rate,
        })
        return config
