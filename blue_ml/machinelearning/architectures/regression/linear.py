import optuna

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge
from darts import TimeSeries

from sklearn.feature_selection import RFECV

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)
from blue_ml.dataprocessing.clustering import (
    fit_cluster_estimator,
    split_columns_by_category,
)


class BlueLinearModel(BlueRegressionModel):
    def _initialize_model(self, params: dict | None = None):
        self.model = RFECV(LinearRegression(**params))


class BlueClusteredLinearModel(BlueRegressionModel):
    def _initialize_model(self, params: dict | None = None):
        self.model = LinearRegression(**params)

    def custom_fit(
        self,
        train: pd.Series,
        covariates: pd.DataFrame,
    ):
        cluster_estimator = fit_cluster_estimator(covariates.values)
        split_covariates = split_columns_by_category(covariates, cluster_estimator)

        self.fit(train=train, covariates=split_covariates)

    def custom_predict(
        self,
        covariates: pd.DataFrame,
    ):
        cluster_estimator = fit_cluster_estimator(covariates.values)
        split_covariates = split_columns_by_category(covariates, cluster_estimator)

        return self.predict(covariates=split_covariates)


class BlueRidge(BlueRegressionModel):

    def _initialize_model(self, params: dict | None = None):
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
