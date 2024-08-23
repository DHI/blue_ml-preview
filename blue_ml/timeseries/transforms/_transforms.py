import pandas as pd
import numpy as np

__all__ = [
    "TransFormGeneric",
    "ApplyFunc",
    "Dir2Components",
    "AssertNames",
    "Resample",
    "Rename",
]


class TransFormGeneric:
    """Generic transformer class to be used in the pipeline"""

    def __init__(self):
        pass

    def fit(self, x, y, **params):
        self.x = x

        if isinstance(x, pd.DataFrame):
            self.feature_names_in_ = x.columns

        self.feature_names_out_ = self.feature_names_in_

        return self

    def get_feature_names_out(self, input_features=None):
        if hasattr(self, "feature_names_out_"):
            return self.feature_names_out_
        else:
            self.feature_names_out_ = input_features
            return input_features

    def transform_date(self, date_index):
        return date_index

    def transform(self, x, **params):
        return x

    def set_output(self, transform):
        return self


class ApplyFunc(TransFormGeneric):
    """Transformer to apply a generic function to (all) the data"""

    def __init__(self, func):
        super().__init__()
        self.func = func

    def transform(self, x, **params):

        x_out = self.func(x)

        return x_out


class Dir2Components(TransFormGeneric):
    """Transformer to convert a direction to its cosine and sine components"""

    def __init__(self, item, replace=True, suffix_x="_X", suffix_y="_Y"):
        super().__init__()
        self.item = item
        self.replace = replace
        self.suffix_x = suffix_x
        self.suffix_y = suffix_y

    def transform(self, x, **params):
        x_out = x
        if isinstance(self.item, str):
            transform_data = x_out[self.item]
        elif isinstance(self.item, int):
            transform_data = x_out.iloc[:, self.item]
        else:
            raise ValueError("Item must be a string or an integer")

        transform_data_x = np.cos(transform_data)
        transform_data_y = np.sin(transform_data)

        x_out[self.item + self.suffix_x] = transform_data_x
        x_out[self.item + self.suffix_y] = transform_data_y

        if self.replace:
            x_out = x_out.drop(self.item, axis=1)
        self.feature_names_out_ = x_out.columns

        return x_out


class AssertNames(TransFormGeneric):
    def __init__(self, items):
        """Component to assert that the input and output names are the same

        Parameters
        ----------
        items : list of str
            List of input and output names
        """
        super().__init__()
        self.items = items

    def transform(self, x, **params):
        for item_in, item_out in zip(self.items, x.columns):
            if item_in != item_out:
                raise ValueError(f"Item assertion fail")

        return x


class Resample(TransFormGeneric):
    def __init__(self, resample_freq):
        """Transformer to resample the time axis of the data

        Parameters
        ----------
        items : list of str
            List of input and output names
        """
        super().__init__()
        self.resample_freq = resample_freq

    def transform(self, x, **params):
        x_out = x
        x_out = x_out.resample(self.resample_freq).mean()

        return x_out


class Rename(TransFormGeneric):
    def __init__(self, rename_dict):
        """Transformer to rename items in the data

        Parameters
        ----------
        rename_dict : dict of str:str
            Mapping of input and output names
        """
        super().__init__()
        self.rename_dict = rename_dict

    def transform(self, x, **params):
        x_out = x.rename(columns=self.rename_dict)

        return x_out
