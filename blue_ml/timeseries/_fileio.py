import xarray as xr
import enum
import pandas as pd
import numpy as np
import mikeio
import matplotlib.pyplot as plt
import os
import platform
import datetime
from typing import (
    Iterable

)


from ._featuretransform import FeatureEngineering

# TODO
# - Expand input options (xarrays, Dataframes, arrays)
# - Create __init__
# - Add check for 'time' dim





def _map_transform_(ds, transforms=None, args=None):
    # Multi transformation (pipeline)
    if hasattr(transforms, '__len__'):
        for fe in transforms:
            if args is None:
                ds = ds.map(fe, keep_attrs=True)
            else:
                ds = ds.map(fe, keep_attrs=True, args=args)
    # Single transformation
    else:
        if args is None:
            args = []
        ds = ds.map(transforms, keep_attrs=True, args=args)
    return ds

def _raname_vars(ds, prefix=None, suffix=None):
    if prefix is None:
        prefix = ''
    if suffix is None:
        suffix = ''
    ds = ds.rename({dv:f'{prefix}{dv}{suffix}' for dv in list(ds.data_vars)})
    return ds

def _as_xarray(ds):
    if isinstance(ds, xr.Dataset):
        return ds
    elif isinstance(ds, xr.DataArray):
        return ds.to_dataset()
    elif isinstance(ds, pd.DataFrame):
        return ds.to_xarray()
    elif isinstance(ds, mikeio.Dataset):
        return ds.to_xarray()
    elif isinstance(ds, mikeio.DataArray):
        return ds.to_xarray().to_dataset()
    else:
        raise ValueError('Input must be a xarray Dataset, DataArray or list of DataArrays')



def _sel_xr_data(ds, feature_name):
    if not isinstance(ds, xr.Dataset):
        raise ValueError('Input must be a xarray Dataset')

    # Sel features
    if feature_name is None: # No spec, select all
        return ds
    elif isinstance(feature_name, str):
        return ds[feature_name].to_dataset()
    elif isinstance(feature_name, int):
        idx = list(ds.data_vars)[feature_name]
        return ds[idx].to_dataset()
    elif hasattr(feature_name, "__len__"): # specify list of features
        return ds[feature_name]
    else: # Single feature
        raise ValueError('Feature name must be a string or list of strings')


class _Attributes():
    _item_type = 'N/A'
    _location_name = 'N/A'


    def __init__(self):
        pass

    def __getitem__(self, key):
        if key == 'item_type':
            return self._item_type
        elif key == 'location_name':
            return self._location_name
        elif key in self.__dict__.keys():
            return self.__dict__[key]
        else:
            raise KeyError(f'{key} not found in attributes')


    def add(self, key, value):
        self.__setattr__(key, value)

    # Item tpye
    def set_item_type(self, item_type):
        self._item_type = item_type
    
    
    @property
    def item_type(self):
        return self._item_type

    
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
        str_location_name = f'   location_name: {self.location_name}'

        str_custom = '\n'.join([f'   {i}: {j}' for i,j in self.__dict__.items()])

        return '\n'.join([str_attr_header,str_item_type,str_location_name,str_custom])



# Class based apporach
class Timeseries:

    _data_arrays_xy_ = xr.Dataset()


    def __init__(self,data=None,*, features=None, labels=None):
        '''
        data = data array
            array of features and labels
        features = data array
            array of features
        labels = data array 
            array of labels
        '''


        if features is not None:
            self.add_feature(features)

        if labels is not None:
            self.add_label(labels)

        self.attrs = _Attributes()


    def __repr__(self):
        # Date time info
        
        str_features = 'no features'
        str_features_h = 'features: 0'
        if 'features' in self._data_arrays_xy_:
            lst_features = self._data_arrays_xy_.features.values
            feature_str = '\n'.join([f'   [{i}] {s}' for i,s in  enumerate(lst_features)])
            str_features = f'X = features ({len(lst_features)}):\n{feature_str}'
            str_features_h = f'features: {len(lst_features)}'

        str_labels = 'no labels'
        str_labels_h = 'labels: 0'
        if 'labels' in self._data_arrays_xy_:
            lst_labels = self._data_arrays_xy_.labels.values
            labels_str = '\n'.join([f'   [{i}] {s}' for i,s in enumerate(lst_labels)])
            str_labels = f'Y = labels ({len(lst_labels)}):\n{labels_str}'
            str_labels_h = f'labels: {len(lst_labels)}'
        
        str_time = 'no time index'
        str_time_h = 'time: 0'
        if 'time' in self._data_arrays_xy_:
            lst_time = pd.to_datetime(self._data_arrays_xy_.time.values)
            date_str = f'   {lst_time[0]:%Y-%m-%d %H:%M:%S} - {lst_time[-1]:%Y-%m-%d %H:%M:%S}'
            str_time = f'time ({len(lst_time)}):\n{date_str}'
            str_time_h = f'time: {len(lst_time)}'

        str_header = ' '.join([str_features_h,str_labels_h,str_time_h])
        str_header = f'Timeseries data ({str_header})'
        
        repr_str = '\n'.join([str_header,str_time, str_features, str_labels])

        return repr_str

    @staticmethod
    def _from_xarray(ds):
        '''Hidden construction method'''
        ts = Timeseries()
        ts._data_arrays_xy_ = ds
        return ts

    def __getitem__(self, idx):

        raise ValueError(f'Timeseries class is not subscriptable. Access using .labels[index] or .features[index]')


    # Dunder methods =================================================
    def isel(self, **kwargs):
        selection = self._data_arrays_xy_.isel(**kwargs)
        return self.__class__._from_xarray(selection)

    def sel(self, **kwargs):
        selection = self._data_arrays_xy_.sel(**kwargs)
        return self.__class__._from_xarray(selection)

    # Class methods =================================================
    def add_feature(self, ds, feature_name=None, transforms=None, args=None, prefix=None,suffix=None):
        # Covnert to XArray
        ds = _as_xarray(ds)

        # Add features
        ds_sel = _sel_xr_data(ds, feature_name)

        # Apply transformation
        if transforms is not None: 
            ds_sel = _map_transform_(ds_sel, transforms=transforms, args=args)

        # Rename variables
        ds_sel = _raname_vars(ds_sel, prefix=prefix,suffix=suffix)

        ds_sel_x  = ds_sel.to_dataarray(dim='features',name='X').transpose('time', 'features')

        # Save
        self._data_arrays_xy_ = self._data_arrays_xy_.merge(ds_sel_x)

            
    def add_label(self, ds, prediction_name=None, prefix=None,suffix=None):
        # Covnert to XArray
        ds = _as_xarray(ds)

        # Add features
        ds_sel = _sel_xr_data(ds, prediction_name)

        # Apply rename
        ds_sel = _raname_vars(ds_sel, prefix=prefix,suffix=suffix)

        ds_sel_y  = ds_sel.to_dataarray(dim='labels',name='Y').transpose('time', 'labels')

        # Save
        self._data_arrays_xy_ = self._data_arrays_xy_.merge(ds_sel_y)

    def add_time_feature(self, cycle='24h', label='time',offset=None):
        # Add offset
        if offset is not None:
            offset = pd.to_timedelta(offset)
        else:       
            offset = pd.Timedelta('0s')
        
        # Get data
        timeax = self._data_arrays_xy_.time

        # Convert to datetime 
        date_time = pd.to_datetime(timeax) - offset
        # Convert cycle to seconds
        cycle = pd.to_timedelta(cycle).total_seconds()

        # Calculte time cycle
        time_cycle =  (date_time.map(pd.Timestamp.timestamp)*2*np.pi)/ (cycle)
        time_cos, time_sin = np.cos(time_cycle), np.sin(time_cycle)

        ds = xr.Dataset({f'{label}_cos': (['time'], time_cos),
                        f'{label}_sin': (['time'], time_sin)},
                        coords={'time': timeax})
        
        ds_sel_x  = ds.to_dataarray(dim='features',name='X')

        # Save
        self._data_arrays_xy_ = self._data_arrays_xy_.merge(ds_sel_x)

    def dropna(self):
        selection = self._data_arrays_xy_.dropna('time')
        return Timeseries(selection)
    
    def transform_features(self, features, transforms=None, args=None, replace=False):
        '''
        Apply inplace transformations to features
        '''
        raise NotImplementedError('Not implemented yet')

    def split(self, locations=[70,90] , incl_start=True, incl_end=True):
        '''
        Split data into subsets, e.g. train, val and test
        '''
        def _split_idx(ds,i):
            if isinstance(i, int) | isinstance(i, float):
                
                return ds.time[int(i*len(ds.time))].values
            else:
                return ds.time.sel(time=i,method='nearest').values

        if not hasattr(locations, '__len__'):
            locations = np.array([locations])

        splits = []

        if incl_start:
            idx = _split_idx(self._data_arrays_xy_,locations[0])
            splits.append(
                self.sel(time=slice(None, idx)).isel(time=slice(None,-1))
                )
            first=1
        for i in range(len(locations)-1):
            idx1 = _split_idx(self._data_arrays_xy_,locations[i])
            idx2 = _split_idx(self._data_arrays_xy_,locations[i+1])
            splits.append(
                self.sel(time=slice(idx1,idx2)).isel(time=slice(None,-1))
                )

        if incl_end:
            idx = _split_idx(self._data_arrays_xy_,locations[-1])
            splits.append(
                self.sel(time=slice(idx,None))
                ) # the isel is to skip 1 timestep

        return splits

    def train_test_split(self, split_threshold = [0.7,0.9]):
        # Legacy
        return self.split(locations=split_threshold)

    def to_dataframe(self):
        return pd.concat([
            self._data_arrays_xy_.X.to_dataframe().unstack(0),
            self._data_arrays_xy_.Y.to_dataframe().unstack(0)],
            axis=1)
    
    def to_xarray(self):
        return self._data_arrays_xy_


    # Remove
    @property
    def _features_(self):
        return self._data_arrays_xy_.X.to_dataframe().unstack(0)['X']

    @property
    def features(self):
        if self.n_features > 0:
            return TimeseriesFeatures(self._data_arrays_xy_['X'].to_dataset(dim='features'))
        else:
            return TimeseriesFeatures(None)
    
    @property
    def n_features(self):
        if 'X' in self._data_arrays_xy_:
            return len(self._data_arrays_xy_.X)
        else:
            return 0
    
    # Remove
    @property
    def _labels_(self):
        return self._data_arrays_xy_.Y.to_dataframe().unstack(0)['Y']
    
    @property
    def labels(self):
        if self.n_labels > 0:
            return TimeseriesLabels(self._data_arrays_xy_['Y'].to_dataset(dim='labels'))
        else:
            return TimeseriesLabels(None)
    

    @property
    def n_labels(self):
        if 'Y' in self._data_arrays_xy_:
            return len(self._data_arrays_xy_.Y)
        else:
            return 0
    
    @property
    def time(self):
        return self._data_arrays_xy_.time.values
    
    

    @property
    def values(self):
        return {
            'features': self.features.names,
            'labels': self.labels.names
        }


    @property
    def values(self):
        return {
            'features': self.features.values,
            'labels': self.labels.values
        }



class _TimeseriesSubset(Timeseries):
    '''Hidden class for subset of timeseries data (olabels or features)  
    '''


    def __init__(self, features=None,labels=None,_id_xy=None, _id_ds=None, _Class=None):
        super().__init__(features=features, labels=labels)
        self._id_xy = _id_xy
        self._id_ds = _id_ds
        self._Class = _Class


    def __getitem__(self, key):
        
        key = self._key_to_str(key)

        if isinstance(key, str):
            if key in self.names:
                ds_ =  self.to_dataset()
                ds_sel = ds_[key]
                return self._Class(ds_sel)
            else:
                item_names = ",".join(self.names)
                raise KeyError(f"No item named: {key}. Valid items: {item_names}")

        if isinstance(key, Iterable):
            raise NotImplementedError(f"Multi-indexed selection is not (yet) supported")

        raise TypeError(f"indexing with a {type(key)} is not (yet) supported")

        return self._Class(self.to_xarray()[key])


    def _key_to_str(self, key):
        '''Supporting function for __getitem__ to convert key to string
        '''
        if isinstance(key, str):
            return key
        if isinstance(key, int):
            return list(self.names)[key]

        raise TypeError(f"indexing with type {type(key)} is not supported")

    def to_xarray(self, as_dataset=True):
        if as_dataset:
            return self.to_dataset()
        else:
            return self.to_dataarray()

    def to_dataset(self):
        return self.to_dataarray().to_dataset(dim=self._id_ds)

    def to_dataarray(self):
        return self._data_arrays_xy_[self._id_xy].transpose('time', self._id_ds)

    def to_dataframe(self):
        return self.to_dataset().to_dataframe()

    @property
    def values(self):
        return self.to_dataarray().values

    @property
    def names(self):
        return list(self._data_arrays_xy_[self._id_ds].values)
    
class TimeseriesFeatures(_TimeseriesSubset):
    def __init__(self, features=None):
        super().__init__(features=features, _id_xy='X', _id_ds='features', _Class=TimeseriesFeatures)


    def __repr__(self):
        # Date time info
        
        str_features = 'no features'
        str_features_h = 'features: 0'
        if 'features' in self._data_arrays_xy_:
            lst_features = self._data_arrays_xy_.features.values
            feature_str = '\n'.join([f'   [{i}] {s}' for i,s in  enumerate(lst_features)])
            str_features = f'X = features ({len(lst_features)}):\n{feature_str}'
            str_features_h = f'features: {len(lst_features)}'

        
        str_time = 'no time index'
        str_time_h = 'time: 0'
        if 'time' in self._data_arrays_xy_:
            lst_time = pd.to_datetime(self._data_arrays_xy_.time.values)
            date_str = f'   {lst_time[0]:%Y-%m-%d %H:%M:%S} - {lst_time[-1]:%Y-%m-%d %H:%M:%S}'
            str_time = f'time ({len(lst_time)}):\n{date_str}'
            str_time_h = f'time: {len(lst_time)}'

        str_header = ' '.join([str_features_h,str_time_h])
        str_header = f'Timeseries Features data ({str_header})'
        
        repr_str = '\n'.join([str_header,str_time, str_features])

        return repr_str


    @staticmethod
    def _from_xarray(ds):
        '''Hidden construction method'''
        ts = TimeseriesFeatures()
        ts._data_arrays_xy_ = ds
        return ts

class TimeseriesLabels(_TimeseriesSubset):
    def __init__(self, labels=None):
        super().__init__(labels=labels, _id_xy='Y', _id_ds='labels', _Class=TimeseriesLabels)

    def __repr__(self):
        # Date time info

        str_labels = 'no labels'
        str_labels_h = 'labels: 0'
        if 'labels' in self._data_arrays_xy_:
            lst_labels = self._data_arrays_xy_.labels.values
            labels_str = '\n'.join([f'   [{i}] {s}' for i,s in enumerate(lst_labels)])
            str_labels = f'Y = labels ({len(lst_labels)}):\n{labels_str}'
            str_labels_h = f'labels: {len(lst_labels)}'
        
        str_time = 'no time index'
        str_time_h = 'time: 0'
        if 'time' in self._data_arrays_xy_:
            lst_time = pd.to_datetime(self._data_arrays_xy_.time.values)
            date_str = f'   {lst_time[0]:%Y-%m-%d %H:%M:%S} - {lst_time[-1]:%Y-%m-%d %H:%M:%S}'
            str_time = f'time ({len(lst_time)}):\n{date_str}'
            str_time_h = f'time: {len(lst_time)}'

        str_header = ' '.join([str_labels_h,str_time_h])
        str_header = f'Timeseries Labels data ({str_header})'
        
        repr_str = '\n'.join([str_header,str_time,  str_labels])

        return repr_str

    @staticmethod
    def _from_xarray(ds):
        '''Hidden construction method'''
        ts = TimeseriesLabels()
        ts._data_arrays_xy_ = ds
        return ts

class ItemType(enum.Enum):
    Undefined = 0,
    SigWaveHeight = 1,
    WavePeriod = 2,
    PeakWavePeriod = 3,
    DirectionalDistribution = 4,
    WaveDirection = 5,
    WindSpeed = 6,
    WindDirection = 7,
    CurrentSpeed = 8,
    CurrentDirection = 9,
    WaterLevel= 10,
    VectorX = 11,
    VectorY = 12,
   

class TimeseriesItem():
    def __init__(self, data=None, time=None, name=None):
        self.data = data
        self.time = time
        self.name = name
