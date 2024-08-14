import optuna
import numpy as np
import pandas as pd

from typing import Union

from darts import TimeSeries
from xgboost import XGBRegressor

from blue_ml.machinelearning.utils import get_index_tuples_for_training, get_values
from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)


class BlueXGBoost(BlueRegressionModel):
    def __init__(self, **kwargs):
        self._set_model(kwargs)

    def _set_model(self, params: dict):
        self.model = XGBRegressor(**params)

    def fit(
        self,
        train: Union[np.array, pd.Series, TimeSeries],
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):

        # TODO: assert train and covariates have same index

        y_ = get_values(train)
        X_ = get_values(covariates)

        idx_fit = np.where(~np.isnan(y_))[0]
        y_ = y_[idx_fit]
        X_ = X_[idx_fit]

        self.model.fit(X=X_, y=y_)

    def predict(
        self,
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):
        X_ = get_values(covariates)
        return self.model.predict(X_)

    def finetune(self, target: TimeSeries, covariates: TimeSeries, n_iters: int = 100):

        def objective(trial):

            # param_space = {
            #     'n_estimators': [50, 100, 200],
            #     'learning_rate': [0.01, 0.1, 0.2],
            #     'max_depth': [3, 5, 7],
            #     'min_child_weight': [1, 3, 5],
            #     'subsample': [0.7, 0.8, 0.9],
            #     'colsample_bytree': [0.7, 0.8, 0.9],
            #     'gamma': [0, 0.1, 0.3],
            #     'reg_alpha': [0, 0.1, 0.5],
            #     'reg_lambda': [1, 1.5, 2],
            # }

            # Define search space for hyperparameters
            learning_rate = trial.suggest_float("learning_rate", 0.1, 0.5)
            n_estimators = trial.suggest_int("n_estimators", 200, 500)
            max_depth = trial.suggest_int("max_depth", 4, 10)
            gamma = trial.suggest_float("gamma", 0, 1)

            xgb_regressor = XGBRegressor(
                learning_rate=learning_rate,
                n_estimators=n_estimators,
                max_depth=max_depth,
                gamma=gamma,
            )

            train_index_tuples = get_index_tuples_for_training(target)
            rmses_ = []
            for train_idx, val_idx in train_index_tuples:

                y_i = target[train_idx].values()
                X_i = covariates[train_idx].values()

                idx_fit = np.where(~np.isnan(y_i))[0]
                y_i = y_i[idx_fit]
                X_i = X_i[idx_fit]

                xgb_regressor.fit(X=X_i, y=y_i)

                # Evaluate model accuracy on validation set
                X_val_i = covariates[val_idx].values()
                y_val_i = target[val_idx].values()

                idx_fit = np.where(~np.isnan(y_val_i))[0]
                y_val_i = y_val_i[idx_fit]
                X_val_i = X_val_i[idx_fit]

                y_val_i_hat = xgb_regressor.predict(X_val_i)

                rmse_i = np.sqrt(np.mean((y_val_i_hat - y_val_i) ** 2))
                rmses_.append(rmse_i)

            return np.mean(rmses_)

        # Set up Optuna study and optimize
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_iters)

        # Print best parameters and best RMSE
        self._set_model(study.best_params)
