"""Keras neural network model implementations."""

import warnings
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Self, Tuple, cast

from tensorflow.keras import Input, Model, Sequential  # type: ignore
from tensorflow.keras.layers import LSTM, Concatenate, Dense, Layer  # type: ignore

from blue_ml.machinelearning.architectures.keras.base_class import (
    BlueKerasFunctional,
    BlueKerasSequential,
)
from blue_ml.timeseries.timeseries import Timeseries


class EdgeType(Enum):
    """Edge type for functional model topology.

    Attributes
    ----------
    N : int
        Independent edges, one per target
    One : int
        Shared edge across all targets
    """

    N = 1
    One = 2


def parse_edge_type(edge: int | str | EdgeType) -> EdgeType:
    """Parse edge type from various input formats.

    Parameters
    ----------
    edge : int, str, or EdgeType
        Edge specification: 1 or "1" for One, "n" or "N" for N

    Returns
    -------
    EdgeType
        Parsed EdgeType enum value

    Raises
    ------
    ValueError
        If edge value is not valid
    """
    if edge in [1, "1", "one", "One"]:
        return EdgeType.One
    elif edge in ["n", "N"]:
        return EdgeType.N
    elif edge == EdgeType.N:
        return EdgeType.N
    elif edge == EdgeType.One:
        return EdgeType.One
    else:
        raise ValueError(f"Invalid edge element '{edge}', should be one of ['1', 'N']")


def _process_kwargs(
    units: List[int] | Tuple[int] | int, **kwargs
) -> List[Dict[str, Any]]:
    """Convert kwargs to a list of dicts with the same length as `units`.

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
    if not isinstance(units, list | tuple):
        units = [units]
    n_units = len(units)

    kwargs_out = [{"units": unit} for unit in units]
    for name, value in kwargs.items():
        if isinstance(value, list | tuple):
            if len(value) != n_units:
                raise ValueError(
                    f"Invalid layer property ('{name}') format, should be as long as number of units: {n_units}"
                )
        else:
            value = [value] * n_units

        for i, value_i in enumerate(value):
            kwargs_out[i].update({name: value_i})

    return kwargs_out


def _sequence_model(
    layer_type: Layer, list_of_kwargs: List[Dict], add_final_dense: bool = True
) -> Sequential:
    """Create a sequence of keras layers of a given type.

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
    seq_model = Sequential([layer_type(**kw) for kw in list_of_kwargs])
    if add_final_dense:
        seq_model.add(Dense(1))
    return seq_model


def _functional_model(
    list_of_kwargs: List[Dict],
    edges: List[EdgeType],
    n_targets: int,
    n_features: int,
) -> Model:
    """Create a functional Keras model with custom topology.

    Builds a functional model with configurable input/output structure based on
    edge specifications. Supports various patterns:
    - N,N,N: Completely independent parallel paths
    - 1,N,1: Shared input, diverge to independent, converge, diverge to outputs
    - 1,1,1: Single shared path throughout

    Parameters
    ----------
    list_of_kwargs : List[Dict]
        Layer configuration dictionaries for each intermediate layer
    edges : List[EdgeType]
        Edge structure for each intermediate step (not including the input)
        Length should be len(list_of_kwargs)
    n_targets : int
        Number of target outputs
    n_features : int
        Number of input features

    Returns
    -------
    Model
        Compiled Keras functional model
    """

    def initial_step(n_features) -> List[Input]:
        """Create inputs with shape of (None, n_features).

        We have a single input layer for all targets.
        """
        # one (1) to many (N)
        return [Input(shape=(n_features,), name="input")]

    def intermediate_step(
        previous_edges, edge, n_targets, layer_args, step_no
    ) -> List[Any]:
        """Create intermediate layers.

        There are four paths ([previous step] to [current step])
        - one (1) to many (N) --<==
        - one (1) to one (1) -----
        - many (N) to many (N) =====
        - many (N) to one (1)  ==>--.
        """
        next_edges = []
        basename = f"step{step_no}_layer"
        # _ to many (N)
        edge = parse_edge_type(edge)
        if edge == EdgeType.N:
            for i in range(n_targets):
                name = f"{basename}{i}"
                if len(previous_edges) > 1:  # many (N) to many (N).
                    next_edges.append(Dense(name=name, **layer_args)(previous_edges[i]))
                else:  # one (1) to many (N).
                    next_edges.append(Dense(name=name, **layer_args)(previous_edges[0]))
        elif edge == EdgeType.One:  # _ to one (1)
            if len(previous_edges) > 1:  # many (N) to one (1)
                concatenated = Concatenate(axis=1, name=f"step{step_no}_concat")(
                    [previous_edges[j] for j in range(n_targets)]
                )
                next_edges = [Dense(name=basename, **layer_args)(concatenated)]
            else:  # one (1) to one (1)
                next_edges = [Dense(name=basename, **layer_args)(previous_edges[0])]

        return next_edges

    def final_step(edge, n_targets) -> List[Any]:
        """Create final output layers with N outputs of shape (None, 1)."""
        final_edges = []
        for i in range(n_targets):
            name = f"output_{i}"
            if len(edge) > 1:
                final_edges.append(Dense(1, name=name)(edge[i]))
            else:
                final_edges.append(Dense(1, name=name)(edge[0]))
        return final_edges

    # 1. Inputs is not an actual Layer but a list of inputs
    input_edges = initial_step(n_features)

    # 2. Here we define the layers
    output_edges = input_edges
    for step, layer_args in enumerate(list_of_kwargs):
        # - Define edge from previous step to current step
        output_edges = intermediate_step(
            output_edges, edges[step], n_targets, layer_args, step
        )

    # 3. Create the final set of layers
    output_edges = final_step(output_edges, n_targets)

    # Create the Functional Model
    return Model(inputs=input_edges, outputs=output_edges)


class BlueLSTM(BlueKerasSequential):
    """LSTM neural network model.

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
            LSTM, add_final_dense=True, list_of_kwargs=seq_model_kwargs
        )

        super().__init__(seq_model, timesteps_width=timesteps_width)


class BlueDense(BlueKerasFunctional):
    """Dense neural network model.

    Parameters
    ----------
    units_per_layer : int or list(int), optional
        Number of units per layer, by default [64, 64]
        If a single value is passed, a single layer is created
        Excludes the final Dense layer of 1 unit
    activation : str or list(str), optional
        Activation function for each layer, by default "relu"
        If a single value is passed, the same activation is used for all layers
    loss : {"mse", "mae", "huber"}, optional
        Loss function to use during training, by default "mse"
    **kwargs : dict
        Additional keyword arguments to be passed to the Dense layers
    """

    def __init__(
        self,
        units_per_layer: Optional[List[int]] = None,
        activation: str = "relu",
        loss: Literal["mse", "mae", "huber"] = "mse",
        **kwargs,
    ):
        if units_per_layer is None:
            units_per_layer = []
        self.seq_model_kwargs = _process_kwargs(
            units=units_per_layer,
            activation=activation,
            **kwargs,
        )

        self.loss = loss

        super().__init__()

        edges = None
        self.tree = [edge.name for edge in self._parse_tree(edges)]

    def _parse_tree(
        self,
        edges: Optional[List[str] | List[EdgeType]],
    ) -> List[EdgeType]:
        n_layers = len(self.seq_model_kwargs)
        if edges is None:
            return [EdgeType.N] * n_layers
        else:
            if len(edges) != n_layers:
                raise ValueError(
                    f"Length of edges ({len(edges)}) must be equal to length of units_per_layer ({n_layers})"
                )
            return [parse_edge_type(edge) for edge in edges]

    def compile_from_series(self, series: Timeseries) -> None:
        """Build and compile the functional model from time series data.

        Extracts feature and target information from the series and constructs
        the functional model based on the configured edge structure.

        Parameters
        ----------
        series : Timeseries
            Training time series containing features and targets
        """
        # This is a duplication in the super class fit() method, but we need to set the model before calling super().fit()
        self._target_names = series.targets.names
        self._feature_names = series.features.names

        func_model = _functional_model(
            list_of_kwargs=self.seq_model_kwargs,
            edges=cast(List[EdgeType], [parse_edge_type(edge) for edge in self.tree]),
            n_targets=self.n_targets,
            n_features=self.n_features,
        )

        super().compile(func_model)

    def fit(
        self,
        ts: Timeseries,
        ts_val: Optional[Timeseries] = None,
        batch_size=32,
        epochs=20,
        callbacks=None,
        early_stopping_patience=2,
    ):
        """Train the dense neural network model.

        Compiles the model from the series data structure and trains it.

        Parameters
        ----------
        ts : Timeseries
            Training time series data with features and targets
        ts_val : Timeseries, optional
            Validation time series data, by default None
        batch_size : int, optional
            Number of samples per batch, by default 32
        epochs : int, optional
            Number of training epochs, by default 20
        callbacks : list, optional
            Keras callbacks to use during training, by default None
        early_stopping_patience : int, optional
            Number of epochs with no improvement before stopping, by default 2
        """
        self.train_test_split(ts)
        self.compile_from_series(ts)

        super().fit(
            ts=ts,
            ts_val=ts_val,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            early_stopping_patience=early_stopping_patience,
        )

    def _add(self, edge_type: EdgeType, units: int, activation: str) -> Self:
        """Add a layer to the model.

        Parameters
        ----------
        edge_type : str
            Type of layer to be added, either "N" or "1"
        units : int

            Number of units in the layer
        activation : str
            Activation function for the layer

        Returns
        -------
        BlueDense
            New instance of BlueDense with the added layer
        """
        self.tree.append(edge_type.name)
        self.seq_model_kwargs.append(
            {
                "units": units,
                "activation": activation,
            }
        )

        return self

    def add_multi(
        self,
        units: int = 64,
        activation: Literal["relu", "sigmoid", "tanh", "softmax", "linear"] = "relu",
    ) -> Self:
        """Add a multi-output layer to the model.

        Parameters
        ----------
        units : int
            Number of units in the layer
        activation : Literal["relu", "sigmoid", "tanh", "softmax", "linear"]
            Activation function for the layer.

        Returns
        -------
        BlueDense
            New instance of BlueDense with the added layer
        """
        return self._add(EdgeType.N, units, activation)

    def add_single(
        self,
        units: int = 64,
        activation: Literal["relu", "sigmoid", "tanh", "softmax", "linear"] = "relu",
    ) -> Self:
        """Add a single-output layer to the model.

        Parameters
        ----------
        units : int
            Number of units in the layer
        activation : Literal["relu", "sigmoid", "tanh", "softmax", "linear"]
            Activation function for the layer.

        Returns
        -------
        BlueDense
            New instance of BlueDense with the added layer
        """
        return self._add(EdgeType.One, units, activation)

    def add_uni(
        self,
        units: int = 64,
        activation: Literal["relu", "sigmoid", "tanh", "softmax", "linear"] = "relu",
    ) -> Self:
        """Add a single-output layer to the model.

        .. deprecated:: 0.3.0
            Use :meth:`add_single` instead.

        Parameters
        ----------
        units : int
            Number of units in the layer
        activation : Literal["relu", "sigmoid", "tanh", "softmax", "linear"]
            Activation function for the layer.

        Returns
        -------
        BlueDense
            New instance of BlueDense with the added layer
        """
        warnings.warn(
            "add_uni is deprecated since version 0.3.0 and will be removed in a future release. "
            "Use add_single instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.add_single(units, activation)

    @classmethod
    def start_multi(cls) -> "BlueDense":
        """Start a new BlueDense model with one input per target.

        .. deprecated:: 0.3.0
            Instantiate :class:`BlueDense` directly instead.

        Returns
        -------
        BlueDense
            New instance of BlueDense with one input per target.
        """
        warnings.warn(
            "start_multi is deprecated since version 0.3.0 and will be removed in a future release. "
            "Use BlueDense(units_per_layer=[], edges=[EdgeType.N]) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return cls(units_per_layer=[], edges=[EdgeType.N])

    @classmethod
    def start_uni(cls) -> "BlueDense":
        """Start a new BlueDense model with a single input shared by all targets.

        .. deprecated:: 0.3.0
            Instantiate :class:`BlueDense` directly instead.

        Returns
        -------
        BlueDense
            New instance of BlueDense with a single input shared by all targets.
        """
        warnings.warn(
            "start_uni is deprecated since version 0.3.0 and will be removed in a future release. "
            "Use BlueDense(units_per_layer=[], edges=[EdgeType.One]) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return cls(units_per_layer=[], edges=[EdgeType.One])
