import tensorflow as tf
import pandas as pd
from ._windowgenerator import WindowGenerator

class ModelSetup:
    def __init__(self, ts_object):
        self.ts_object = ts_object
    def setup_model(self, model, input_width=1,label_width=1,shift=0, loss=tf.keras.losses.MeanSquaredError(),optimizer='rmsprop', metrics=None):
        self.model = model
        #self.model.build(input_shape=(None, self.ts_object.n_features))
        self.model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

        # split train, val, test
        self.ds_XY_train, self.ds_XY_val, self.ds_XY_test = self.ts_object.train_test_split()

        # Setup window
        w = WindowGenerator(input_width=input_width, label_width=label_width, shift=shift, train_df=self.ds_XY_train, val_df=self.ds_XY_val, test_df=self.ds_XY_test)
        self.window = w

    def fit(self, epochs=10, **kwargs):
        self.model.fit(self.window.train, epochs=epochs,
                validation_data=self.window.val, **kwargs)

    def evaluate(self):
        val_performance = self.model.evaluate(self.window.val, verbose=0, return_dict=True)
        performance = self.model.evaluate(self.window.test, verbose=0, return_dict=True)
        return val_performance, performance

    def predict(self, data=None):

        if data is None:
            data = self.window.test_df.features

        if isinstance(data, pd.DataFrame):
            nd_data = data.values
            time_ax = data.index

        # Getcolumn labels from ts_object
        column_labels = list(self.window.test_df.labels.columns)

        # Apply prediction
        nd_pred = self.model.predict(nd_data)
        # To dataframe
        df_pred = pd.DataFrame(nd_pred, index=time_ax, columns = column_labels)

        return df_pred

    @property
    def summary(self):
        return self.model.summary()

class ModelPresets:
    @staticmethod
    def Linear():
        seq_model = tf.keras.Sequential([
            tf.keras.layers.Dense(units=1)
        ])

        return seq_model
    
    @staticmethod
    def Dense():
        seq_model = tf.keras.Sequential([
            tf.keras.layers.Dense(units=64, activation='relu'),
            tf.keras.layers.Dense(units=64, activation='relu'),
            tf.keras.layers.Dense(units=1)
        ])
        return seq_model
    
    @staticmethod
    def MultiStepDense():
        seq_model = tf.keras.Sequential([
            # Shape: (time, features) => (time*features)
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(units=32, activation='relu'),
            tf.keras.layers.Dense(units=32, activation='relu'),
            tf.keras.layers.Dense(units=1),
            # Add back the time dimension.
            # Shape: (outputs) => (1, outputs)
            tf.keras.layers.Reshape([1, -1]),
        ])
        return seq_model
    
    @staticmethod
    def LSTM():
        seq_model = tf.keras.Sequential([
            tf.keras.layers.LSTM(32, return_sequences=True),
            tf.keras.layers.Dense(units=1)
        ])
        return seq_model