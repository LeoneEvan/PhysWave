"""
Feature Mining layers converted from PyTorch to TensorFlow 2.x.

Three parallel classifier paths:
- Path1: operates on the full merged feature
- Path2/3: operate on masked features during training, full feature during eval
"""

import tensorflow as tf

# PyTorch nn.Linear uses kaiming_uniform by default
_KAIMING = tf.keras.initializers.VarianceScaling(
    scale=2.0, mode="fan_in", distribution="uniform"
)


class ClassifierPath(tf.keras.layers.Layer):
    def __init__(self, input_dim: int, num_classes: int = 6, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.num_classes = num_classes

        self.dense1 = tf.keras.layers.Dense(512, kernel_initializer=_KAIMING)
        self.act1 = tf.keras.layers.LeakyReLU(negative_slope=0.2)
        self.drop1 = tf.keras.layers.Dropout(0.2)

        self.dense2 = tf.keras.layers.Dense(256, kernel_initializer=_KAIMING)
        self.act2 = tf.keras.layers.LeakyReLU(negative_slope=0.2)
        self.drop2 = tf.keras.layers.Dropout(0.2)

        self.dense3 = tf.keras.layers.Dense(64, kernel_initializer=_KAIMING)
        self.act3 = tf.keras.layers.LeakyReLU(negative_slope=0.2)
        self.drop3 = tf.keras.layers.Dropout(0.1)

        self.out = tf.keras.layers.Dense(num_classes, kernel_initializer=_KAIMING)

    def call(self, x, training=None):
        x = self.drop1(self.act1(self.dense1(x)), training=training)
        x = self.drop2(self.act2(self.dense2(x)), training=training)
        x = self.drop3(self.act3(self.dense3(x)), training=training)
        return self.out(x)

    def get_config(self):
        config = super().get_config()
        config.update({"input_dim": self.input_dim, "num_classes": self.num_classes})
        return config


class FeatureMining(tf.keras.layers.Layer):
    def __init__(self, input_dim: int, num_classes: int = 6, **kwargs):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.path1 = ClassifierPath(input_dim, num_classes, name="path1")
        self.path2 = ClassifierPath(input_dim, num_classes, name="path2")
        self.path3 = ClassifierPath(input_dim, num_classes, name="path3")

    def call(self, merged, mask_result1, mask_result2, training=None):
        out1 = self.path1(merged, training=training)
        if training:
            out2 = self.path2(mask_result1, training=training)
            out3 = self.path3(mask_result2, training=training)
        else:
            out2 = out1
            out3 = out1
        return out1, out2, out3

    def get_config(self):
        config = super().get_config()
        config.update({"input_dim": self.input_dim, "num_classes": self.num_classes})
        return config
