from itertools import combinations
from typing import List, Optional, Tuple, Union

import numpy as np
import optuna
from darts import TimeSeries as DartsTimeSeries  # type: ignore[import-untyped]
from darts.utils.model_selection import train_test_split  # type: ignore[import-untyped]
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor  # type: ignore[import-untyped]
from sklearn.feature_selection import RFECV  # type: ignore[import-untyped]
from sklearn.multioutput import MultiOutputRegressor  # type: ignore[import-untyped]

from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)
from blue_ml.timeseries import Timeseries


def get_index_tuples_for_training(
    series: DartsTimeSeries, n_folds: int = 5, val_size: float = 0.2
) -> List[Tuple[DartsTimeSeries]]:
    """Given a series, it returns a list of n_folds tuples. Each tuple contains two consecutive
    datetimeindex series, which are extracted from the time index of the input series.


    Parameters
    ----------
    series : TimeSeries
        Series to be used to train a model.
    n_folds : int, optional
        Number of splits for training, by default 5
    val_size : float, optional
        Proportion of validation size in each fold, by default 0.2

    Returns
    -------
    List[Tuple[TimeSeries]]
        _description_
    """

    def get_all_combinations(lst: List[int]) -> List[Tuple[int]]:
        def values_are_consecutive(iterator_):
            return all([b - a == 1 for a, b in zip(iterator_[:-1], iterator_[1:])])

        lst.sort()

        all_combinations = []
        for r in range(1, len(lst) + 1):
            # Generate combinations of length r and add them to the all_combinations list
            all_combinations.extend(combinations(lst, r))

        consecutive_combinations = [
            c for c in all_combinations if values_are_consecutive(c)
        ]
        return consecutive_combinations

    def filter_combinations(all_combinations: List[Tuple[int]]) -> List[Tuple[int]]:
        """Returns a list of tuples with the combinations of elements where each element appears the same number of times.

        Parameters
        ----------
        all_combinations : List[Tuple]
            _description_

        Returns
        -------
        List[Tuple]
            _description_
        """

        lengths = sorted({len(tup) for tup in all_combinations})

        filtered_combinations = []
        for length in lengths:
            combinations_of_length = [
                comb for comb in all_combinations if len(comb) == length
            ]
            unique_elements = {num for comb in combinations_of_length for num in comb}
            element_count = {num: 0 for num in unique_elements}

            filtered_combinations_of_length = []
            for comb in combinations_of_length:
                # Check if all elements in the combination are not used and if the element is in the combination
                if all(element_count[element] == 0 for element in comb):
                    filtered_combinations_of_length.append(comb)
                    # Increment the count for each element in the combination
                    for element in comb:
                        element_count[element] += 1
            filtered_combinations.extend(filtered_combinations_of_length)

        # Remove duplicates and sort the final list of filtered combinations
        filtered_combinations = sorted(
            set(filtered_combinations), key=lambda x: (len(x), x)
        )

        return filtered_combinations

    all_combinations = get_all_combinations(list(range(n_folds)))
    filtered_combinations = filter_combinations(all_combinations)

    time_index = series.time_index

    len_series = len(time_index)
    chunk_size = len_series // n_folds

    train_test_tuples = []
    for fold in filtered_combinations:
        i = fold[0]
        if len(fold) > 1:
            j = fold[-1]
        else:
            j = i + 1
        slice_i = slice(i * chunk_size, j * chunk_size)
        train_test_tuples.append(train_test_split(time_index[slice_i], val_size))

    return train_test_tuples


class BlueGBoost(BlueRegressionModel):
    def _initialize_model(self, params: Optional[dict] = None):
        # Extract parameters with defaults
        all_params = params or {}
        gb_params = all_params.get('gb_params', {})
        multi_output = all_params.get('multi_output', False)
        use_rfecv = all_params.get('use_rfecv', False)
        rfecv_params = all_params.get('rfecv_params', {})
        
        self._use_rfecv = use_rfecv
        estimator = GradientBoostingRegressor(**gb_params)
        if multi_output:
            estimator = MultiOutputRegressor(estimator)

        if self._use_rfecv:
            rfecv_params["importance_getter"] = self._importance
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator

    @staticmethod
    def _importance(
        estimator: Union[GradientBoostingRegressor, MultiOutputRegressor],
    ) -> np.ndarray:
        if isinstance(estimator, MultiOutputRegressor):
            feature_importances = []
            for estimator in estimator.estimators_:
                feature_importances.append(estimator.feature_importances_)

            return np.mean(feature_importances, axis=0)
        elif isinstance(estimator, GradientBoostingRegressor):
            return estimator.feature_importances_
        else:
            raise ValueError("Invalid estimator type")

    def finetune(
        self,
        series: Timeseries,
        n_iters: int = 100,
    ):
        X_ = series.features.values
        y_ = series.targets.values
        if y_.shape[1] == 1:
            y_ = y_.ravel()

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

            xgb_regressor = GradientBoostingRegressor(
                learning_rate=learning_rate,
                n_estimators=n_estimators,
                max_depth=max_depth,
            )

            # TODO: adapt the following for loop to work with custom class Timeseries
            train_index_tuples = get_index_tuples_for_training(y_)
            rmses_ = []
            for train_idx, val_idx in train_index_tuples:
                y_i = y_[train_idx].values()
                X_i = X_[train_idx].values()

                idx_fit = np.where(~np.isnan(y_i))[0]
                y_i = np.ravel(y_i[idx_fit])
                X_i = X_i[idx_fit]

                xgb_regressor.fit(X=X_i, y=y_i)

                # Evaluate model accuracy on validation set
                X_val_i = X_[val_idx].values()
                y_val_i = y_[val_idx].values()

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
        self._initialize_model(study.best_params)


class BlueHGBoost(BlueRegressionModel):
    def _initialize_model(self, params: Optional[dict] = None):
        # Extract parameters with defaults
        all_params = params or {}
        gb_params = all_params.get('gb_params', {})
        multi_output = all_params.get('multi_output', False)
        use_rfecv = all_params.get('use_rfecv', False)
        rfecv_params = all_params.get('rfecv_params', {})
        
        self._use_rfecv = use_rfecv
        estimator = HistGradientBoostingRegressor(**gb_params)
        if multi_output:
            estimator = MultiOutputRegressor(estimator)

        if self._use_rfecv:
            rfecv_params["importance_getter"] = self._importance
            self.model = RFECV(estimator, **rfecv_params)
        else:
            self.model = estimator

    @staticmethod
    def _importance(
        estimator: Union[HistGradientBoostingRegressor, MultiOutputRegressor],
    ) -> np.ndarray:
        if isinstance(estimator, MultiOutputRegressor):
            feature_importances = []
            for estimator in estimator.estimators_:
                feature_importances.append(estimator.feature_importances_)

            return np.mean(feature_importances, axis=0)
        elif isinstance(estimator, HistGradientBoostingRegressor):
            return estimator.feature_importances_
        else:
            raise ValueError("Invalid estimator type")

    def finetune(
        self,
        series: Timeseries,
        n_iters: int = 100,
    ):
        X_ = series.features.values
        y_ = series.targets.values
        if y_.shape[1] == 1:
            y_ = y_.ravel()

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

            xgb_regressor = GradientBoostingRegressor(
                learning_rate=learning_rate,
                n_estimators=n_estimators,
                max_depth=max_depth,
            )

            # TODO: adapt the following for loop to work with custom class Timeseries
            train_index_tuples = get_index_tuples_for_training(y_)
            rmses_ = []
            for train_idx, val_idx in train_index_tuples:
                y_i = y_[train_idx].values()
                X_i = X_[train_idx].values()

                idx_fit = np.where(~np.isnan(y_i))[0]
                y_i = np.ravel(y_i[idx_fit])
                X_i = X_i[idx_fit]

                xgb_regressor.fit(X=X_i, y=y_i)

                # Evaluate model accuracy on validation set
                X_val_i = X_[val_idx].values()
                y_val_i = y_[val_idx].values()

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
        self._initialize_model(study.best_params)
