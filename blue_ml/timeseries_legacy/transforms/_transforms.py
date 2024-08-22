from .._timeseries_item import QuantityType as _quantity_type
import numpy as np

__all__ = [
    'ToComponents',
    ]

class ToComponents:

    def __init__(self,unit='deg', suffix='_x', item_mag=None, item_dir=None):
        self.unit = unit
        self.suffix = suffix
        self._quantity_out=(_quantity_type.VectorComponent, _quantity_type.VectorComponent)

        if unit == 'deg':
            self.conv = 1*np.pi/180
            self.conv_inv = 180/np.pi
        else:
            self.conv = 1
            self.conv_inv = 1

        self.item_mag = item_mag
        self.item_dir = item_dir
    
    def fit(self, x):
        self.shp = x.shape[1]
        if self.shp == 1:
            # Only direction specified
            item_mag = None
            item_dir = 0
        elif self.shp == 2:
            # Both magnitude and direction specified
            item_mag = 0
            item_dir = 1

        # if items NOT specified by user, apply 'auto' items
        if self.item_mag is None:
            self.item_mag = item_mag
        if self.item_dir is None:
            self.item_dir = item_dir
            
    # Do nothing
    def transform_time(self, time):
        return time

    def transform_quantity(self , qty):
        # Qty is a placeholder
        return self._quantity_out

    def transform_name(self, names):
        names_out = ['','']
        if self.shp == 1:
            names_out[0] = names[self.item_dir] + '_X'
            names_out[1] = names[self.item_dir] + '_Y'
        elif self.shp == 2:
            names_out[0] = names[self.item_mag] + '_X'
            names_out[1] = names[self.item_mag] + '_Y'
        return names_out
        
    def transform(self, x):
        if self.shp == 1:
            return np.array([
                1 * np.cos(self.conv *x[:,self.item_dir]),
                1 * np.sin(self.conv *x[:,self.item_dir])]).T
        elif self.shp == 2:
            return np.array([
                x[:,self.item_mag] * np.cos(self.conv *x[:,self.item_dir]),
                x[:,self.item_mag] * np.sin(self.conv *x[:,self.item_dir])]).T
        return np.cos(np.deg2rad(x))

    def inverse_transform(self, x):
        return np.rad2deg(np.arccos(x))

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

