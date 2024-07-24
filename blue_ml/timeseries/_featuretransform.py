import numpy as np


class FeatureEngineering:
    @staticmethod
    def set_1(x):
        return np.ones_like(x)


    @staticmethod
    def x_comp(x,unit='rad', suffix='_x'):
        if suffix is not None:
            if hasattr(x,'name'):
                x.name = f'{x.name}{suffix}'

        # Apply calc
        if unit == 'rad':
            return np.cos(x)
        elif unit == 'deg':
            return np.cos(np.deg2rad(x))
        else:
            raise ValueError('Unit must be rad or deg')
    
    @staticmethod
    def y_comp(x,unit='rad', suffix='_y'):
        # Add suffix
        if suffix is not None:
            if hasattr(x,'name'):
                x.name = f'{x.name}{suffix}'

        # Apply calc
        if unit == 'rad':
            return np.sin(x)
        elif unit == 'deg':
            return np.sin(np.deg2rad(x))
        else:
            raise ValueError('Unit must be rad or deg')