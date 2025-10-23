import numpy as np
import optuna
from sklearn.feature_selection import RFECV  # type: ignore[import-untyped]
from sklearn.linear_model import LinearRegression, Ridge  # type: ignore[import-untyped]

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)
from blue_ml.timeseries import Timeseries


class BlueLinearModel(BlueRegressionModel):
    def _initialize_model(
        self, lm_params: dict = {}, *, use_rfecv: bool = False, rfecv_params: dict = {}
    ):
        self._use_rfecv = use_rfecv
        estimator = LinearRegression(**lm_params)
        if self._use_rfecv:
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator


class BlueRidge(BlueRegressionModel):
    def _initialize_model(
        self, ridge_params={}, *, use_rfecv: bool = False, rfecv_params: dict = {}
    ):
        self._use_rfecv = use_rfecv
        estimator = Ridge(**ridge_params)
        if self._use_rfecv:
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator

    def finetune(self, series: Timeseries, n_iters: int = 100):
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
