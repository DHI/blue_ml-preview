import optuna

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge
from darts import TimeSeries

from sklearn.feature_selection import RFECV
from sklearn.mixture import GaussianMixture

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)


class BlueLinearModel(BlueRegressionModel):

    def _initialize_model(self, params: dict | None = None):
        self.model = RFECV(LinearRegression(**params))


class BlueClusteredLinearModel(BlueRegressionModel):
    def _initialize_model(self, params: dict | None = None):
        self.model = LinearRegression(**params)

    def _fit_cluster_estimator(self, X: np.array, max_n_clusters: int = 10):
        aic_results = []
        n_cluster_options = range(2, max_n_clusters)
        for n_clusters in n_cluster_options:
            aic_results.append(GaussianMixture(n_components=n_clusters).fit(X).aic(X))

        n_clusters = list(n_cluster_options)[np.argmin(aic_results)]
        self.cluster_estimator = GaussianMixture(n_components=n_clusters).fit(X)

    @staticmethod
    def split_columns_by_category(
        df: pd.DataFrame, cluster_labels: np.array
    ) -> pd.DataFrame:
        new_columns = {}

        for col in df.columns:
            for category in np.unique(cluster_labels):
                new_col_name = f"{col}_{category}"
                new_columns[new_col_name] = df[col].where(cluster_labels == category, 0)

        new_df = pd.DataFrame(new_columns)

        return new_df

    def custom_fit(
        self,
        train: pd.Series,
        covariates: pd.DataFrame,
    ):
        self._fit_cluster_estimator(covariates.values)
        cluster_labels = self.cluster_estimator.predict(covariates.values)
        split_covariates = self.split_columns_by_category(covariates, cluster_labels)

        self.fit(train=train, covariates=split_covariates)

    def custom_predict(
        self,
        covariates: pd.DataFrame,
    ):
        cluster_labels = self.cluster_estimator.predict(covariates.values)
        split_covariates = self.split_columns_by_category(covariates, cluster_labels)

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
