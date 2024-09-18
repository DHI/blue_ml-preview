from .base_class import BlueKeras
import tensorflow as tf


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


class BlueLSTM(BlueKeras):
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

    def __init__(
        self, timesteps_width=6, units_per_layer=[64, 64], activation="tanh", **kwargs
    ):
        seq_model_kwargs = _process_kwargs(
            units=units_per_layer,
            activation=activation,
            return_sequences=True,
            **kwargs,
        )
        # Override return_sequences for the last layer (e.g. True, True, False)
        seq_model_kwargs[-1]["return_sequences"] = False

        seq_model = _sequence_model(
            tf.keras.layers.LSTM, add_final_dense=True, list_of_kwargs=seq_model_kwargs
        )

        super().__init__(seq_model, timesteps_width=timesteps_width)


class BlueDense(BlueKeras):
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

        seq_model = _sequence_model(
            tf.keras.layers.Dense, add_final_dense=True, list_of_kwargs=seq_model_kwargs
        )

        super().__init__(seq_model, timesteps_width=1)
