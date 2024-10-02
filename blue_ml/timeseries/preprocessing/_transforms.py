import numpy as np
from .._itemtype import ItemType


class Transformer:
    def __init__(self):
        pass

    def __repr__(self):
        name = type(self).__name__
        return f"Transformer.{name}"

    @staticmethod
    def _as_x_(x):
        if hasattr(x, "values"):
            return np.array(x.values)
        if isinstance(x, np.ndarray):
            return x
        if isinstance(x, list):
            return np.array(x)
        raise ValueError("Unknown input type")

    @classmethod
    def from_function(cls, func):
        tr = cls()
        tr._transform = func
        return tr

    def fit(self, x):
        pass

    def transform(self, x):
        x = self._as_x_(x)
        return self._transform(x)

    # Default: do nothing
    def transform_names(self, names):
        return names

    def transform_quantity(self, qty):
        # Qty is a placeholder
        return qty

    # Default: do nothing
    def transform_time(self, time):
        return time

    def fit_transform(self, x):
        x = self._as_x_(x)
        self.fit(x)
        return self.transform(x)

    def _transform(self, x):
        return x


class ToComponents(Transformer):

    def __init__(self, unit="deg"):
        self.unit = unit
        self._item_out = (ItemType.VectorX, ItemType.VectorY)

        if unit == "deg":
            self.conv = 1 * np.pi / 180
            self.conv_inv = 180 / np.pi
        else:
            self.conv = 1
            self.conv_inv = 1

    def fit(self, x):
        self.shp = x.shape[1]

    def transform_quantity(self, qty):
        # Qty is a placeholder
        return self._item_out

    def transform_name(self, names):
        names_out = ["", ""]

        names_out[0] = names[0] + "_X"
        names_out[1] = names[0] + "_Y"

        return names_out

    def _transform(self, x):

        return np.array(
            [1 * np.cos(self.conv * x[:, 0]), 1 * np.sin(self.conv * x[:, 0])]
        ).T

    def inverse_transform(self, x):
        """"""
        return np.rad2deg(np.arccos(x))


class TransformMaps:
    templates = {
        ("item_type", ItemType.WaveDirection): ToComponents(unit="deg"),
    }

    @classmethod
    def auto_transform(cls, attrs):
        """_summary_

        Parameters
        ----------
        attrs : dict
            _description_

        Returns
        -------
        Transformer
            _description_
        """ """"""
        for keypair, tr in cls.templates.items():
            if keypair[0] in attrs:
                if attrs[keypair[0]] == keypair[1]:
                    return tr
        return None
