"""
DNN predictor module for CMAF Target Strength Generator.

Implements the Target Strength Prediction functional block (Figure 2b
in the paper): a 4-layer DNN that predicts TS from target brightness,
area, and location.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def predictor(norm):
    """Build and compile the DNN predictor model.

    Architecture:
        Normalization -> Dense(64, relu) -> Dense(32, relu)
        -> Dense(16, relu) -> Dense(1)

    Args:
        norm: A tf.keras.layers.Normalization layer, pre-adapted
              to the training data.

    Returns:
        Compiled Keras Sequential model.
    """
    model = keras.Sequential([
        norm,
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(1),
    ])

    model.compile(
        loss='mean_squared_error',
        optimizer=tf.keras.optimizers.Adam(0.001),
    )
    return model
