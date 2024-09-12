from numpy import ndarray
from sklearn.pipeline import Pipeline
from .._timeseries import Timeseries, _TimeseriesData
from sklearn.utils._set_output import ADAPTERS_MANAGER, get_columns, _wrap_method_output


class BlueAdapter:
    """Adapter for BlueML containers. Unstable, but works for proof of concept."""

    container_lib = "blueml"

    def create_container(self, X_output, X_original, columns, inplace=True):
        """Create container from `X_output` with additional metadata.

        Parameters
        ----------
        X_output : {ndarray, dataframe}
            Data to wrap.

        X_original : {ndarray, dataframe}
            Original input dataframe. This is used to extract the metadata that should
            be passed to `X_output`, e.g. pandas row index.

        columns : callable, ndarray, or None
            The column names or a callable that returns the column names. The
            callable is useful if the column names require some computation. If `None`,
            then no columns are passed to the container's constructor.

        inplace : bool, default=False
            Whether or not we intend to modify `X_output` in-place. However, it does
            not guarantee that we return the same object if the in-place operation
            is not possible.

        Returns
        -------
        wrapped_output : container_type
            `X_output` wrapped into the container type.
        """
        columns = get_columns(columns)

        if not inplace or not isinstance(X_output, Timeseries):
            if isinstance(X_output, _TimeseriesData):
                return Timeseries(X_output)

            if isinstance(X_output, Timeseries):
                index = X_output.time
                columns_ = X_output.names
                attrs_ = X_output._attrs
                feature_names = X_output._feature_names
                target_names = X_output._target_names

            elif isinstance(X_original, Timeseries):
                index = X_original.time
                columns_ = X_original.names
                attrs_ = X_original._attrs
                feature_names = X_original._feature_names
                target_names = X_original._target_names

            else:
                index = None
                columns_ = None
                attrs_ = None
                feature_names = None
                target_names = None

            if isinstance(X_output, Timeseries):
                index = X_output.time
            elif isinstance(X_original, Timeseries):
                index = X_original.time
            else:
                index = None

            # We don't pass columns here because it would intend columns selection
            # instead of renaming.

            X_output = Timeseries._init_from_values(
                X_output,
                index=index,
                columns=columns_,
                attrs=attrs_,
                feature_names=feature_names,
                target_names=target_names,
            )

        if columns is not None:
            Xt = self.rename_columns(X_output, columns)
            # Xt.attrs = X_output.attrs
            return Xt

        return X_output

    def is_supported_container(self, X):
        """Return True if X is a supported container.

        Parameters
        ----------
        Xs: container
            Containers to be checked.

        Returns
        -------
        is_supported_container : bool
            True if X is a supported container.
        """
        return isinstance(X, Timeseries)

    def rename_columns(self, X, columns):
        """Rename columns in `X`.

        Parameters
        ----------
        X : container
            Container which columns is updated.

        columns : ndarray of str
            Columns to update the `X`'s columns with.

        Returns
        -------
        updated_container : container
            Container with new names.
        """

        # X._names = columns
        return X

    def hstack(self, Xs):
        """Stack containers horizontally (column-wise).

        Parameters
        ----------
        Xs : list of containers
            List of containers to stack.

        Returns
        -------
        stacked_Xs : container
            Stacked containers.
        """

        raise NotImplementedError("hstack is not implemented for Timeseries")


ADAPTERS_MANAGER.register(BlueAdapter())


class BluePipeline(Pipeline):
    """Pipeline of transforms with a final estimator, wrapping the scikit-learn
    :class:`sklearn.pipeline.Pipeline` class.
    Unique features of the :class:`BluePipeline` class include:
    - Timeseries-aware transformations: The pipeline can handle Timeseries objects"""

    def __init__(self, steps, *, memory=None, verbose=False):
        """Pipeline of transforms with a final estimator, wrapping the scikit-learn
        :class:`sklearn.pipeline.Pipeline` class.
        Unique features of the :class:`BluePipeline` class include:
        - Timeseries-aware transformations: The pipeline can handle Timeseries objects

        Parameters
        ----------
        steps :  list of tuples
            List of (name of step, estimator) tuples that are to be chained in
            sequential order. To be compatible with the scikit-learn API, all steps
            must define `fit`. All non-last steps must also define `transform`. See
            :ref:`Combining Estimators <combining_estimators>` for more details.
        memory : str or object with the joblib.Memory interface, default=None
            Used to cache the fitted transformers of the pipeline.
        verbose : bool, default=False
            If True, the time elapsed while fitting each step will be printed as it
            is completed.
        """
        super().__init__(steps, memory=memory, verbose=verbose)
        # Makes I/O consistent with BlueML
        self.set_output(transform="blueml")
        # Hook on "inverse_transform"  output wrapper
        for step_name, step in self.steps:
            # Only wrap methods defined by cls itself
            if "inverse_transform" not in step.__class__.__dict__:
                continue
            wrapped_method = _wrap_method_output(getattr(step.__class__, "inverse_transform"), "transform")
            setattr(step.__class__, "inverse_transform", wrapped_method)

    def inverse_transform(self, X=None, **params) :
        """Apply `inverse_transform` for each step in a reverse order.

        All estimators in the pipeline must support `inverse_transform`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_transformed_features)
            Data samples, where ``n_samples`` is the number of samples and
            ``n_features`` is the number of features. Must fulfill
            input requirements of last step of pipeline's
            ``inverse_transform`` method.

        **params : dict of str -> object
            Parameters requested and accepted by steps. Each step must have
            requested certain metadata for these parameters to be forwarded to
            them.

            .. versionadded:: 1.4
                Only available if `enable_metadata_routing=True`. See
                :ref:`Metadata Routing User Guide <metadata_routing>` for more
                details.

        Returns
        -------
        X : Timeseries
            Inverse transformed data, that is, data in the original feature
            space.
        """
        X = super().inverse_transform(X, **params)
        return X
