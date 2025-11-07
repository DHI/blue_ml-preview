"""Linear regression models."""

from typing import Optional

import numpy as np
import optuna
from sklearn.feature_selection import RFECV  # type: ignore[import-untyped]
from sklearn.linear_model import LinearRegression, Ridge  # type: ignore[import-untyped]

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)
from blue_ml.timeseries import Timeseries


class BlueLinearModel(BlueRegressionModel):
    """Linear regression model with optional recursive feature elimination.

    This class provides a wrapper around scikit-learn's LinearRegression model
    with support for recursive feature elimination using cross-validation (RFECV)
    to automatically select the most important features.

    Parameters
    ----------
    params : dict, optional
        Model configuration parameters. Expected keys:
        - lm_params : dict, optional
            Parameters to pass to sklearn.linear_model.LinearRegression
        - use_rfecv : bool, optional
            Whether to use recursive feature elimination with cross-validation
        - rfecv_params : dict, optional
            Parameters to pass to sklearn.feature_selection.RFECV
    """

    def _initialize_model(self, params: Optional[dict] = None):
        # Extract parameters with defaults
        all_params = params or {}
        lm_params = all_params.get("lm_params", {})
        use_rfecv = all_params.get("use_rfecv", False)
        rfecv_params = all_params.get("rfecv_params", {})

        self._use_rfecv = use_rfecv
        estimator = LinearRegression(**lm_params)
        if self._use_rfecv:
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator


class BlueRidge(BlueRegressionModel):
    """Ridge regression model with optional feature selection and hyperparameter tuning.

    This class provides a wrapper around scikit-learn's Ridge regression model
    with support for recursive feature elimination (RFECV) and automated
    hyperparameter optimization using Optuna.

    Parameters
    ----------
    params : dict, optional
        Model configuration parameters. Expected keys:
        - ridge_params : dict, optional
            Parameters to pass to sklearn.linear_model.Ridge
        - use_rfecv : bool, optional
            Whether to use recursive feature elimination with cross-validation
        - rfecv_params : dict, optional
            Parameters to pass to sklearn.feature_selection.RFECV
    """

    def _initialize_model(self, params: Optional[dict] = None):
        # Extract parameters with defaults
        all_params = params or {}
        ridge_params = all_params.get("ridge_params", {})
        use_rfecv = all_params.get("use_rfecv", False)
        rfecv_params = all_params.get("rfecv_params", {})

        self._use_rfecv = use_rfecv
        estimator = Ridge(**ridge_params)
        if self._use_rfecv:
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator

    def finetune(self, series: Timeseries, n_iters: int = 100):
        """Optimize ridge regression hyperparameters using Optuna.

        Uses Bayesian optimization to find the best alpha parameter for ridge
        regression by minimizing RMSE on the training data.

        Parameters
        ----------
        series : Timeseries
            Training data containing features and targets
        n_iters : int, optional
            Number of optimization trials to run, by default 100
        """

        def objective(trial):
            alpha = trial.suggest_float("alpha", 0, 100)

            ridge_regressor = Ridge(
                alpha=alpha,
            )

            X_ = series.features.values
            y_ = series.targets.values

            ridge_regressor.fit(X=X_, y=y_)
            y_val_hat = ridge_regressor.predict(X_)
            rmse = np.sqrt(np.mean((y_val_hat - y_) ** 2))

            return rmse

        # Set up Optuna study and optimize
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_iters)

        # Print best parameters and best RMSE
        self._initialize_model(study.best_params)
