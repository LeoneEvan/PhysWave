"""
Masking Strategy layer converted from PyTorch to TensorFlow 2.x.

During training, randomly generates complementary masks (rho2 + rho3 = 1)
and applies them to create two masked feature sets.
During inference, returns the input unchanged (twice).
"""

import tensorflow as tf


class MaskingStrategy(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # These store the current masking ratios (used by the loss function)
        self.current_rho2 = tf.Variable(0.5, trainable=False, name="current_rho2")
        self.current_rho3 = tf.Variable(0.5, trainable=False, name="current_rho3")

    def call(self, inputs, training=None):
        if training:
            batch_size = tf.shape(inputs)[0]
            feature_dim = tf.shape(inputs)[1]

            # Sample rho2 uniformly from [0.1, 0.9]
            rho2 = tf.random.uniform([], minval=0.1, maxval=0.9)
            rho3 = 1.0 - rho2

            self.current_rho2.assign(rho2)
            self.current_rho3.assign(rho3)

            random_vals = tf.random.uniform([batch_size, feature_dim])

            mask1 = tf.cast(random_vals >= rho2, inputs.dtype)
            mask2 = tf.cast(1.0, inputs.dtype) - mask1

            masked_features_1 = inputs * mask2
            masked_features_2 = inputs * mask1

            return masked_features_1, masked_features_2
        else:
            return inputs, inputs

    def get_config(self):
        return super().get_config()
