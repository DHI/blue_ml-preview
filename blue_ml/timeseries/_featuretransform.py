import numpy as np


class XComponent:

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __call__(self, x):
        self.fit(x)
        return self.transform(x)

    def fit(self):
        pass

    def transform(self, x):
        return np.cos(np.deg2rad(x))

    def inverse_transform(self, x):
        return np.rad2deg(np.arccos(x))

    def fit_transform(self, x):
        self.fit()
        return self.transform(x)


class FeatureEngineering:
    @staticmethod
    def set_1(x):
        return np.ones_like(x)

    @staticmethod
    def x_comp(x, unit="rad", suffix="_x"):
        if suffix is not None:
            if hasattr(x, "name"):
                x.name = f"{x.name}{suffix}"

        # Apply calc
        if unit == "rad":
            return np.cos(x)
        elif unit == "deg":
            return np.cos(np.deg2rad(x))
        else:
            raise ValueError("Unit must be rad or deg")

    @staticmethod
    def y_comp(x, unit="rad", suffix="_y"):
        # Add suffix
        if suffix is not None:
            if hasattr(x, "name"):
                x.name = f"{x.name}{suffix}"

        # Apply calc
        if unit == "rad":
            return np.sin(x)
        elif unit == "deg":
            return np.sin(np.deg2rad(x))
        else:
            raise ValueError("Unit must be rad or deg")
