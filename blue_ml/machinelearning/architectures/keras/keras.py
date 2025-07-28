from typing import Dict, List, Tuple

from tensorflow.keras import Input, Model, Sequential  # type: ignore
from tensorflow.keras.layers import LSTM, Concatenate, Dense, Layer  # type: ignore

from enum import Enum

from blue_ml.machinelearning.architectures.keras.base_class import (
    BlueKerasFunctional,
    BlueKerasSequential,
)
from blue_ml.timeseries.timeseries import Timeseries


class TreeElement(Enum):
    N: 1
    One: 2


def _parse_tree_element(element: int | str | TreeElement) -> TreeElement:
    if element in [1, "1"]:
        return TreeElement.One
    elif element in ["n", "N"]:
        return TreeElement.N
    else:
        raise ValueError("Invalid tree element, should be one of ['1', 'N']")


def _process_kwargs(units: List[int] | Tuple[int] | int, **kwargs):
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
    seq_model = Sequential([layer_type(**kw) for kw in list_of_kwargs])
    if add_final_dense:
        seq_model.add(Dense(1))
    return seq_model


def _functional_model(
    list_of_kwargs: List[Dict],
    tree_branches: List[str],
    n_targets: int,
    n_features: int,
) -> Model:
    """
    Simplified setup of functional model.

    INPUT (N | 1) -> OUTPUT [LAYER_0 (N | 1), LAYER_1 (N | 1), ... LAYER_final (N)]

    Note only the inputs, and intermediate steps are defined. The final step is always a Dense layer with 1 unit.

    For example
    N,N,N
    =======
    4 steps, completely independant

    1,N,1
    -<=>-<=
    4 steps, start from same input, diverge to independant branches, converge to single output before diverging to final outputs

    """

    def initial_step(branch, n_targets, n_features) -> List[Input]:
        """
        Create inputs with shape of (None, n_features).
        Number of inputs can be 1 shared by all targets (dependant input layer, tree = "1") or
            one for every target (independant input layers, tree = "N")
        """
        # one (1) to many (N)
        branch = _parse_tree_element(branch)
        if branch == TreeElement.One:
            return [Input(shape=(n_features,), name="input")]
        # many (N) to many (N)
        elif branch == TreeElement.N:
            return [
                Input(shape=(n_features,), name="input_{0}".format(i))
                for i in range(n_targets)
            ]

    def intermediate_step(
        tree_previous, branch, n_targets, layer_args, step_no
    ) -> List[Layer]:
        """
        Intermediate layers - there are four paths ([previous step] to [current step])
        - one (1) to many (N) --<==
        - one (1) to one (1) -----
        - many (N) to many (N) =====
        - many (N) to one (1)  ==>--
        """
        tree_next = []
        basename = f"step{step_no}_layer"
        # _ to many (N)
        branch = _parse_tree_element(branch)
        if branch == TreeElement.N:
            for i in range(n_targets):
                name = f"{basename}{i}"
                # many (N) to many (N).
                if len(tree_previous) > 1:
                    tree_next.append(Dense(name=name, **layer_args)(tree_previous[i]))
                # one (1) to many (N).
                else:
                    tree_next.append(Dense(name=name, **layer_args)(tree_previous[0]))
        # _ to one (1)
        elif branch == TreeElement.One:
            # many (N) to one (1)
            if len(tree_previous) > 1:
                tree_next = Concatenate(axis=1, name=f"step{step_no}_concat")(
                    [tree_previous[j] for j in range(n_targets)]
                )
                tree_next = [Dense(name=basename, **layer_args)(tree_next)]
            # one (1) to one (1)
            else:
                tree_next = [Dense(name=basename, **layer_args)(tree_previous[0])]

        return tree_next

    def final_step(tree, n_targets) -> List[Layer]:
        """
        Final step; will always have N outputs of shape (None, 1)
        """
        # Final output
        tree_final = []
        for i in range(n_targets):
            name = f"ouput_{i}"
            if len(tree) > 1:
                tree_final.append(Dense(1, name=name)(tree[i]))
            else:
                tree_final.append(Dense(1, name=name)(tree[0]))
        return tree_final

    # 1. Inputs is not an actual Layer but a list of inputs
    tree_inputs = initial_step(tree_branches[0], n_targets, n_features)

    # 2. Here we define the layers
    tree_outputs = tree_inputs
    for step_no, layer_args in enumerate(list_of_kwargs):
        # Get settings for Dense layer
        tree_branch = tree_branches[step_no + 1]
        # Define branch connection from previous step to current step
        tree_outputs = intermediate_step(
            tree_outputs, tree_branch, n_targets, layer_args, step_no
        )

    # 3. Create the final set of layers
    tree_outputs = final_step(tree_outputs, n_targets)

    # Create the Functional Model
    return Model(inputs=tree_inputs, outputs=tree_outputs)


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
    """Dense neural network model

    Parameters
    ----------
    units_per_layer : int or list(int), optional
        Number of units per layer, by default [64, 64]
        If a single value is passed, a single layer is created
        Excludes the final Dense layer of 1 unit
    tree  : list(str), optional
        Tree structure of the model, by default ["N", "N", "N"]
        First branch is the input layer, thus have one element more than units_per_layer
        Each element in the list is either "N" or "1"
        "N" indicates that the branch will have one input per target
        "1" indicates that the branch will have a single input shared by all targets
    activation : str or list(str), optional
        Activation function for each layer, by default "relu"
        If a single value is passed, the same activation is used for all layers
    **kwargs : dict
        Additional keyword arguments to be passed to the Dense layers
    """

    def __init__(
        self,
        units_per_layer: List[int] = [],
        tree: List[str] = None,
        activation: str = "relu",
        **kwargs,
    ):
        self.seq_model_kwargs = _process_kwargs(
            units=units_per_layer,
            activation=activation,
            **kwargs,
        )

        self.tree = self._parse_tree(tree)
        super().__init__()

    def _parse_tree(
        self,
        tree: List[str] | List[TreeElement],
    ) -> List[TreeElement]:
        n_layers = len(self.seq_model_kwargs)
        if tree is None:
            return [TreeElement.N] * n_layers
        else:
            if len(tree) != len(n_layers) + 1:
                raise ValueError(
                    f"Length of tree ({len(tree)}) must be 1 longer than length of units_per_layer ({n_layers})"
                )
            return [_parse_tree_element(branch) for branch in tree]

    def compile(self, series: Timeseries) -> None:
        # This is a duplication in the super class fit() method, but we need to set the model before calling super().fit()
        self._target_names = series.targets.names
        self._feature_names = series.features.names

        func_model = _functional_model(
            list_of_kwargs=self.seq_model_kwargs,
            tree_branches=self.tree,
            n_targets=self.n_targets,
            n_features=self.n_features,
        )

        super().compile(func_model)

    def fit(
        self,
        ts: Timeseries,
        ts_val: Timeseries = None,
        batch_size=32,
        epochs=20,
        callbacks=None,
        early_stopping_patience=2,
    ):
        self.train_test_split(ts)
        self.compile(ts)

        super().fit(
            ts=ts,
            ts_val=ts_val,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            early_stopping_patience=early_stopping_patience,
        )

    def _add(self, tree_type: str, units: int, activation: str):
        """Add a layer to the model

        Parameters
        ----------
        tree_type : str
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

        chain = BlueDense.__new__(BlueDense)
        chain.tree = self.tree.copy()
        chain.seq_model_kwargs = self.seq_model_kwargs.copy()
        chain.tree.append(tree_type)
        chain.seq_model_kwargs.append(
            {
                "units": units,
                "activation": activation,
            }
        )
        return chain

    def add_multi(self, units: int = 64, activation: str = "relu"):
        """Add a multi-output layer to the model

        Parameters
        ----------
        units : int
            Number of units in the layer
        activation : str
            Activation function for the layer.
        Returns
        -------
        BlueDense
            New instance of BlueDense with the added layer
        """
        return self._add("N", units, activation)

    def add_uni(self, units: int = 64, activation: str = "relu"):
        """Add a single-output layer to the model

        Parameters
        ----------
        units : int
            Number of units in the layer
        activation : str
            Activation function for the layer.
        Returns
        -------
        BlueDense
            New instance of BlueDense with the added layer
        """
        return self._add("1", units, activation)

    @classmethod
    def _start(cls, tree_type: str | int | TreeElement):
        """Start a new BlueDense model with a given tree type

        Parameters
        ----------
        tree_type : str
            Type of tree to be used in the model, either "N" or "1"
            "N" indicates that the branch will have one input per target
            "1" indicates that the branch will have a single input shared by all targets
        Returns
        -------
        BlueDense
            New instance of BlueDense with the given tree type
        """
        chain = cls()
        chain.tree = [tree_type]
        chain.seq_model_kwargs = []
        return chain

    @classmethod
    def start_multi(cls):
        """Start a new BlueDense model with one input per target.
        Returns
        -------
        BlueDense
            New instance of BlueDense with with one input per target.
        """
        return BlueDense._start("N")

    @classmethod
    def start_uni(cls):
        """Start a new BlueDense model with a single input shared by all targets.
        Returns
        -------
        BlueDense
            New instance of BlueDense with with a single input shared by all targets.
        """
        return BlueDense._start("1")
