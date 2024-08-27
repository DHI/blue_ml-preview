import optuna

import numpy as np

from typing import Optional

from sklearn.linear_model import LinearRegression, Ridge
from darts import TimeSeries

from sklearn.feature_selection import RFECV

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)


class BlueLinearModel(BlueRegressionModel):
    def _initialize_model(self, params: dict | None = None):
        use_rfecv = False
        if "use_rfecv" in params.keys():
            use_rfecv = params["use_rfecv"]
            del params["use_rfecv"]

        if use_rfecv:
            self.model = RFECV(LinearRegression(**params))
        else:
            self.model = LinearRegression(**params)


class BlueRidge(BlueRegressionModel):

    def _initialize_model(self, params: Optional[dict] = {}):
        self.model = Ridge(**params)

    def finetune(self, target: TimeSeries, covariates: TimeSeries, n_iters: int = 100):

        def objective(trial):

            alpha = trial.suggest_float("alpha", 0, 100)

            ridge_regressor = Ridge(
                alpha=alpha,
            )

            ridge_regressor.fit(X=covariates.values(), y=target.values())
            y_val_hat = ridge_regressor.predict(covariates.values())
            rmse = np.sqrt(np.mean((y_val_hat - target.values()) ** 2))

            return rmse

        # Set up Optuna study and optimize
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_iters)

        # Print best parameters and best RMSE
        self._initialize_model(study.best_params)
