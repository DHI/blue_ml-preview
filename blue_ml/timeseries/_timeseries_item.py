import enum
import numpy as np
import pandas as pd
from copy import deepcopy

class QuantityType(enum.Enum):
    Magnitude = 0
    Direction = 1
    VectorComponent =2

    def __repr__(self):
        return self.name

    @staticmethod
    def _validate(qty):
        if not isinstance(qty, QuantityType):
            raise ValueError(f'Quantity type must be a QuantityType enum, not {type(qty)}')

        return True

class ItemType(enum.Enum):
    Undefined = 0
    SigWaveHeight = 1
    WavePeriod = 2
    PeakWavePeriod = 3
    DirectionalDistribution = 4
    WaveDirection = 5
    WindSpeed = 6
    WindDirection = 7
    CurrentSpeed = 8
    CurrentDirection = 9
    WaterLevel= 10
    VectorX = 11
    VectorY = 12


    def __repr__(self):
        return self.name
   

class _tsIndexer():
    def __init__(self,ts):
        self._ts = ts
        self._ds = ts._ds # Pandas series

    def __getitem__(self, key):
        return TimeseriesItem(self._ds.loc[key],attrs=self._ts.attrs)

class _tsiIndexer():
    def __init__(self,ts):
        self._ts = ts
        self._ds = ts._ds # Pandas series

    def __getitem__(self, key):
        return TimeseriesItem(self._ds.iloc[key],attrs=self._ts.attrs)



class _Attributes():
    _item_type = ItemType.Undefined
    _transforms = None
    _location_name = None


    def __init__(self):
        pass

    # Item tpye
    def set_item_type(self, item_type):
        self._item_type = item_type
    @property
    def item_type(self):
        return self._item_type


    # Transforms
    def set_transforms(self, transforms, is_fitted=False):
        self._transforms = transforms
        self._is_trans_fitted = is_fitted
    @property
    def transforms(self):
        return self._transforms
    
    # Location name
    def set_location_name(self, location_name):
        self._location_name = location_name
    @property
    def location_name(self):
        return self._location_name

    def __repr__(self):
        # Attributes
        str_attr_header = 'Attributes:'
        # item type
        str_item_type = f'   item_type: {self.item_type}'
        str_transforms = f'   transforms: {str(self.transforms)}'
        str_location_name = f'   location_name: {self.location_name}'

        return '\n'.join([str_attr_header,str_item_type,str_transforms,str_location_name])


class TimeseriesItem():

    def __init__(self, data=None,*, time=None, quantity_type=QuantityType.Magnitude, item_type=ItemType.Undefined, transforms=None, location_name=None, attrs=None):
        # pandas.Series
        if isinstance(data, pd.Series):
            self._ds = pd.DataFrame(data)
        # pandas.DataFrame
        elif isinstance(data, pd.DataFrame):
            self._ds = data.copy()
        # numpy array or List
        elif isinstance(data, np.ndarray) | isinstance(data, list):
            self._ds = pd.DataFrame(data)
            if time is not None:
                self._ds.index = pd.to_datetime(time) 
        elif isinstance(data, TimeseriesItem):
            self = data.copy()
        else:
            raise ValueError('Data must be a pandas series or numpy array')
        

        # Inheret indexers from Pandas series
        self.loc = _tsIndexer(self)
        self.iloc = _tsiIndexer(self)


        # Quantity type
        self.set_quantity_type(quantity_type)

        # Set attributes
        if attrs is None:
            self.attrs = _Attributes()
            self.attrs.set_item_type(item_type)
            self.attrs.set_transforms(transforms)
            self.attrs._is_trans_fitted = False
            self.attrs.set_location_name(location_name)
        else:
            self.attrs = attrs

    
    def __getitem__(self, key):
        return TimeseriesItem(self._ds[key])


    def __len__(self):
        return len(self._ds)

    def set_quantity_type(self, quantity_type):
        shp = self.shape
        no_items = shp[1]
        if no_items > 1:
            if not hasattr(quantity_type, '__len__'):
                raise ValueError(f'Number of quantity types must match number of items ({no_items})')
            else:
                if len(quantity_type) != no_items:
                    raise ValueError(f'Number of quantity types must match number of items ({no_items})')
                else:
                    self._quantity_type = quantity_type

        else:
            if not hasattr(quantity_type, '__len__'):
                self._quantity_type = [quantity_type]
            else:
                self._quantity_type = quantity_type

        for qty in self._quantity_type:
            QuantityType._validate(qty)


    @property
    def is_transform_fitted(self):
        return self.attrs._is_trans_fitted

    @property
    def time(self):
        return self._ds.index

    @property
    def values(self):
        return self._ds.values

    @values.setter
    def values(self, values):
        shp_in = self._ds.values.shape
        shp_out = values.shape
        if shp_in != shp_out:
            raise ValueError(f'Input shape {shp_in} does not match output shape {shp_out}')
        self._ds = self._ds.where(np.full(self._ds.values.shape, False), values)


    @property
    def shape(self):
        return self._ds.shape


    @property
    def names(self):
        return self._ds.columns
    @names.setter
    def names(self, names):
        self._ds.columns = names

    # Item tpye
    @property
    def item_type(self):
        return self.attrs._item_type
    # Transforms
    @property
    def transforms(self):
        return self.attrs._transforms
    @property
    def location_name(self):
        return self.attrs._location_name




    # Transform data
    def fit_transform(self):
        transform_pipeline = self.attrs._transforms
        ts_tmp = self.copy()

        # Items to transform
        trans_values = ts_tmp.values
        trans_names = ts_tmp.names
        trans_qty = ts_tmp._quantity_type
        trans_time = ts_tmp.time
        
        if transform_pipeline is not None:
            
            for transform in transform_pipeline:
                # Transform values only
                trans_values = transform.fit_transform(trans_values)

                # Custom Timeseries tranforms
                ## Transform names
                if hasattr(transform,'transform_name'):
                    trans_names = transform.transform_name(trans_names)
                ## Transform quantity
                if hasattr(transform, 'transform_quantity'):
                    trans_qty = transform.transform_quantity(trans_qty)

                ## Transform quantity
                if hasattr(transform, 'transform_time'):
                    trans_time = transform.transform_time(trans_time)


        _ds = pd.DataFrame(trans_values, index=trans_time, columns=trans_names) 
        ts_tmp._ds = _ds
        ts_tmp.set_quantity_type(trans_qty)

        # Update transforms in copied Timeseries (because of inplace operations)
        ts_tmp.attrs.set_transforms(transform_pipeline, is_fitted=True)
        return ts_tmp

    def transform(self):
        if not self.attrs._is_trans_fitted:
            raise ValueError('.fit_transform() must be called before transform()')   
        transform_pipeline = self.attrs._transforms
        ts_tmp = self.copy()

        # Items to transform
        trans_values = ts_tmp.values
        trans_names = ts_tmp.names
        trans_qty = ts_tmp._quantity_type
        trans_time = ts_tmp.time
        
        if transform_pipeline is not None:
            
            for transform in transform_pipeline:
                # Transform values only
                trans_values = transform.transform(trans_values)

                # Custom Timeseries tranforms
                ## Transform names
                if hasattr(transform,'transform_name'):
                    trans_names = transform.transform_name(trans_names)
                ## Transform quantity
                if hasattr(transform, 'transform_quantity'):
                    trans_qty = transform.transform_quantity(trans_qty)

                ## Transform quantity
                if hasattr(transform, 'transform_time'):
                    trans_time = transform.transform_time(trans_time)


        _ds = pd.DataFrame(trans_values, index=trans_time, columns=trans_names) 
        ts_tmp._ds = _ds
        ts_tmp.set_quantity_type(trans_qty)

        return ts_tmp


    def inverse_transform(self):
        transform_pipeline = self.attrs._transforms
        ts_tmp = self.copy()

        # Items to transform
        trans_values = ts_tmp.values
        trans_names = ts_tmp.names
        trans_qty = ts_tmp._quantity_type
        trans_time = ts_tmp.time
        
        if transform_pipeline is not None:
            
            for transform in np.flip(transform_pipeline):
                # Transform values only
                if hasattr(transform, 'inverse_transform'):
                    trans_values = transform.inverse_transform(trans_values)
                else:
                    raise ValueError(f'Inverse transform not implemented for {transform}')

                # Custom Timeseries tranforms
                ## Transform names
                if hasattr(transform,'transform_name'):
                    trans_names = transform.transform_name(trans_names)
                ## Transform quantity
                if hasattr(transform, 'transform_quantity'):
                    trans_qty = transform.transform_quantity(trans_qty)
                ## Transform quantity
                if hasattr(transform, 'transform_time'):
                    trans_time = transform.transform_time(trans_time)


        _ds = pd.DataFrame(trans_values, index=trans_time, columns=trans_names) 
        ts_tmp._ds = _ds
        ts_tmp.set_quantity_type(trans_qty)

        # Update transforms in copied Timeseries (because of inplace operations)
        ts_tmp.attrs._transforms = transform_pipeline
        return ts_tmp

    # Return data
    def to_series(self):
        return self._ds
    def to_dataframe(self):
        return pd.DataFrame(self._ds)

    def copy(self):
        return deepcopy(self)

    def __repr__(self):

        def str_names(names):
            return ' '*25 +''+', '.join("{:10}".format(x) for x in names) + ','

        def str_vals(vals):
            return ', '.join("{:10.4f}".format(x) for x in vals)

        def str_types(types):
            return ' '*25 +''+', '.join("{:10}".format(x.name) for x in types) + ','

        def str_col(time, val):
            str_val = str_vals(val)
            return f'   {time:%Y-%m-%d %H:%M:%S} : [{str_val}],'
        # Name
        str_name = str_names(self.names)
        str_time_hdr = f"'' (time : {len(self.time)})"
        # Time
        lst_time = pd.to_datetime(self.time.values)
        date_str = f'   {lst_time[0]:%Y-%m-%d %H:%M:%S} - {lst_time[-1]:%Y-%m-%d %H:%M:%S}'

        # Values
        str_values=[]
        if len(self.time) > 6:
            for i in [0,1,2,-3,-2,-1]:
                str_values.append(str_col(self.time[i],self.values[i]))
                if i ==2:
                    str_values.append('   ...')
        else:
            for i in range(len(self.time)):
                str_values.append(str_col(self.time[i],self.values[i]))
        str_values = '\n'.join(str_values)

        # Qty types
        str_types = str_types(self._quantity_type)

        # Attributes
        str_attr = self.attrs.__repr__()


        # Combine
        repr_str = '\n'.join([str_name,str_types,str_values,str_attr])
        return repr_str




