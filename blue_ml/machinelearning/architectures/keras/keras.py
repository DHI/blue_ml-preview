from .base_class import BlueKeras
import tensorflow as tf


class BlueLSTM(BlueKeras):
    def __init__(self, timesteps_width=6):
        seq_model = tf.keras.Sequential(
            [
                tf.keras.layers.LSTM(64, return_sequences=True),
                tf.keras.layers.LSTM(64, return_sequences=False),
                tf.keras.layers.Dense(units=1),
            ],
            name="LSTM",
        )

        super().__init__(seq_model, timesteps_width=timesteps_width)


class BlueDense(BlueKeras):
    def __init__(self):
        seq_model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(units=64, activation="relu"),
                tf.keras.layers.Dense(units=64, activation="relu"),
                tf.keras.layers.Dense(units=1),
            ],
            name="Dense",
        )

        super().__init__(seq_model, timesteps_width=1)
