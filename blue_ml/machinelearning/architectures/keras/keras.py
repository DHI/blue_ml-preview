from .base_class import BlueKerasSequential, BlueKerasFunctional
import tensorflow as tf
from tensorflow.keras.layers import Concatenate
from tensorflow.keras import Model, Input
from blue_ml.timeseries import Timeseries


def _process_kwargs(units, **kwargs):
    """Converts kwargs to a list of dicts with the same length as `units`

    Parameters
    ----------
    units : int, or list or tuple of int
        Number of units in each layer
    kwargs : key-pair or key-list of pairs
        Keyword arguments to be passed to each layer
        If a single value is passed, it is used for all layers

    Returns
    -------
    List of dict
        List of sequentual kwargs to be passed to each layer
    """

    kwargs_out = []

    # Parse inputs
    if not isinstance(units, list | tuple):
        units = [units]
    n_units = len(units)

    for i, unit in enumerate(units):
        kwargs_out.append({"units": unit})

    for k, v in kwargs.items():
        if not isinstance(v, list | tuple):
            v = [v] * n_units

        if len(v) != n_units:
            raise ValueError(f"Length of {k} does not match length of units_per_layer")

        for i in range(n_units):
            kwargs_out[i][k] = v[i]

    return kwargs_out


def _sequence_model(layer_type, list_of_kwargs, add_final_dense=True):
    """Create a sequence of keras layers of a given type

    Parameters
    ----------
    layer_type : `tensorflow.keras.layers.Layer`
        Type of layer to be used in the model
    list_of_kwargs : List of dict
        Keyword arguments to be passed to each layer
    add_final_dense : bool, optional
        Whether to add a final Dense layer with 1 unit
        Default is True

    Returns
    -------
    List of `layer_type` layers
        List of layers to be used in a keras model
    """
    seq_model = tf.keras.Sequential([layer_type(**kw) for kw in list_of_kwargs])
    if add_final_dense:
        seq_model.add(tf.keras.layers.Dense(1))
    return seq_model


def _functional_model(kwargs, n_targets, n_features):
    # Let's start with inputs. There are two paths
    # This will determine if the same layer or independent layers are used for each target
    # one (1) to many (N); all targets start with the same set of features
    # many (N) to many (N)
    kwarg0 = kwargs[0]
    tree0 = kwarg0["tree"]
    inputs = []

    # many (N) to many (N)
    if tree0 == "N":
        n_inputs = n_targets
        for i in range(n_targets):
            inputs.append(Input(shape=(n_features,), name="input_{0}".format(i)))

    # one (1) to many (N)
    elif tree0 == "1":
        n_inputs = 1
        inputs = [Input(shape=(n_features,), name="input")]

    # Intermediate outputs. There are four paths
    # (ia) one (1) to many (N)
    # (ib) one (1) to one (1)
    # (iia) many (N) to many (N)
    # (iib) many (N) to one (1)
    x0 = inputs
    for k, kwarg in enumerate(kwargs):

        tree = kwarg["tree"]
        layer_args = {k: v for k, v in kwarg.items() if k != "tree"}
        x = []

        # .to many (N)
        if tree == "N":
            for i in range(n_inputs):
                # many (N) to many (N)
                if len(x0) > 1:
                    x.append(tf.keras.layers.Dense(**layer_args)(x0[i]))
                # one (1) to many (N)
                else:
                    x.append(tf.keras.layers.Dense(**layer_args)(x0[0]))
        # .....to one (1)
        elif tree == "1":
            # many (N) to one (1)
            if len(x0) > 1:
                x = Concatenate(axis=1)([x0[j] for j in range(n_inputs)])
                x = [tf.keras.layers.Dense(**layer_args)(x)]
            # one (1) to one (1)
            else:
                x = [tf.keras.layers.Dense(**layer_args)(x0[0])]
        x0 = x

    # Final output
    x = []
    for i in range(n_targets):
        if len(x0) > 1:
            x.append(tf.keras.layers.Dense(1, name="ouput_{0}".format(i))(x0[i]))
        else:
            x.append(tf.keras.layers.Dense(1, name="ouput_{0}".format(i))(x0[0]))

    return Model(inputs=inputs, outputs=x)


class BlueLSTM(BlueKerasSequential):
    """LSTM neural network model

    Parameters
    ----------
    timesteps_width : int, optional
        Number of timesteps to be used as input, by default 6
    units_per_layer : int or list(int), optional
        Number of units per layer, by default [64, 64]
        If a single value is passed, a single layer is created
        Excludes the final Dense layer of 1 unit
    activation : str or list(str), optional
        Activation function for each layer, by default "tanh"
        If a single value is passed, the same activation is used for all layers
    **kwargs : dict
        Additional keyword arguments to be passed to the Dense layers
    """

    def __init__(self, timesteps_width=6, units_per_layer=[64, 64], activation="tanh", **kwargs):
        seq_model_kwargs = _process_kwargs(
            units=units_per_layer,
            activation=activation,
            return_sequences=True,
            **kwargs,
        )
        # Override return_sequences for the last layer (e.g. True, True, False)
        seq_model_kwargs[-1]["return_sequences"] = False

        seq_model = _sequence_model(tf.keras.layers.LSTM, add_final_dense=True, list_of_kwargs=seq_model_kwargs)

        super().__init__(seq_model, timesteps_width=timesteps_width)


class _BlueDenseOld(BlueKerasSequential):
    """Dense neural network model

    Parameters
    ----------
    units_per_layer : int or list(int), optional
        Number of units per layer, by default [64, 64]
        If a single value is passed, a single layer is created
        Excludes the final Dense layer of 1 unit
    activation : str or list(str), optional
        Activation function for each layer, by default "relu"
        If a single value is passed, the same activation is used for all layers
    **kwargs : dict
        Additional keyword arguments to be passed to the Dense layers
    """

    def __init__(self, units_per_layer=[64, 64], activation="relu", **kwargs):
        seq_model_kwargs = _process_kwargs(
            units=units_per_layer,
            activation=activation,
            **kwargs,
        )

        seq_model = _sequence_model(tf.keras.layers.Dense, add_final_dense=True, list_of_kwargs=seq_model_kwargs)

        super().__init__(seq_model, timesteps_width=1)


class BlueDense(BlueKerasFunctional):
    """Dense neural network model

    Parameters
    ----------
    units_per_layer : int or list(int), optional
        Number of units per layer, by default [64, 64]
        If a single value is passed, a single layer is created
        Excludes the final Dense layer of 1 unit
    activation : str or list(str), optional
        Activation function for each layer, by default "relu"
        If a single value is passed, the same activation is used for all layers
    **kwargs : dict
        Additional keyword arguments to be passed to the Dense layers
    """

    def __init__(self, units_per_layer=[64, 64], tree=["N", "N"], activation="relu", **kwargs):
        self.seq_model_kwargs = _process_kwargs(
            units=units_per_layer,
            tree=tree,
            activation=activation,
            **kwargs,
        )

    def fit(
        self,
        series: Timeseries,
        series_val: Timeseries = None,
        batch_size=32,
        epochs=20,
        callbacks=None,
        early_stopping_patience=2,
    ):
        self.n_targets = series.n_targets
        self.n_features = series.n_features

        func_model = _functional_model(self.seq_model_kwargs, self.n_targets, self.n_features)
        self.compile(func_model)

        super().fit(
            series=series,
            series_val=series_val,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            early_stopping_patience=early_stopping_patience,
        )
