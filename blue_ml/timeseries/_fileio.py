import xarray as xr
import pandas as pd
import numpy as np
import mikeio
import matplotlib.pyplot as plt
import os
import platform
import datetime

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



# Class based apporach
class Timeseries:

    _data_arrays_xy_ = xr.Dataset()


    def __init__(self, data=None):
        if data is not None:
            if isinstance(data, xr.Dataset):
                self._data_arrays_xy_ = data


    def __repr__(self):
        # Date time info
        str_features = 'no features'
        if 'n_features' in self._data_arrays_xy_:
            lst_features = self._data_arrays_xy_.n_features.values
            feature_str = '\n'.join([f'   {s}' for s in  lst_features])
            str_features = f'X = features ({len(lst_features)}):\n{feature_str}'

        str_labels = 'no labels'
        if 'n_labels' in self._data_arrays_xy_:
            lst_labels = self._data_arrays_xy_.n_labels.values
            labels_str = '\n'.join([f'   {s}' for s in  lst_labels])
            str_labels = f'Y = labels ({len(lst_labels)}):\n{labels_str}'
        
        str_time = 'no time index'
        if 'time' in self._data_arrays_xy_:
            lst_time = pd.to_datetime(self._data_arrays_xy_.time.values)
            date_str = f'   {lst_time[0]:%Y-%m-%d %H:%M:%S} - {lst_time[-1]:%Y-%m-%d %H:%M:%S}'
            str_time = f'time ({len(lst_time)}):\n{date_str}'
        
        repr_str = '\n'.join([str_time, str_features, str_labels])

        return repr_str

    # Dunder methods =================================================
    def isel(self, **kwargs):
        selection = self._data_arrays_xy_.isel(**kwargs)
        return Timeseries(selection)

    def sel(self, **kwargs):
        selection = self._data_arrays_xy_.sel(**kwargs)
        return Timeseries(selection)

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

        ds_sel_x  = ds_sel.to_dataarray(dim='n_features',name='X')

        # Save
        self._data_arrays_xy_ = self._data_arrays_xy_.merge(ds_sel_x)

            
    def add_label(self, ds, prediction_name=None, prefix=None,suffix=None):
        # Covnert to XArray
        ds = _as_xarray(ds)

        # Add features
        ds_sel = _sel_xr_data(ds, prediction_name)

        # Apply rename
        ds_sel = _raname_vars(ds_sel, prefix=prefix,suffix=suffix)

        ds_sel_y  = ds_sel.to_dataarray(dim='n_labels',name='Y')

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
        
        ds_sel_x  = ds.to_dataarray(dim='n_features',name='X')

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

    @property
    def features(self):
        return self._data_arrays_xy_.X.to_dataframe().unstack(0)['X']
    
    @property
    def n_features(self):
        return len(self._data_arrays_xy_.X)
    
    @property
    def labels(self):
        return self._data_arrays_xy_.Y.to_dataframe().unstack(0)['Y']
    
    @property
    def n_labels(self):
        return len(self._data_arrays_xy_.Y)
    
    @property
    def time(self):
        return self._data_arrays_xy_.time.values
    
    
    @property
    def train(self):
        return self._data_arrays_xy_.sel(time=slice(self._data_arrays_xy_.time[0],self._data_arrays_xy_.time[int(split_threshold_i[0]*len(self._data_arrays_xy_.time))]))
    
    @property
    def val(self):
        return self._data_arrays_xy_.sel(time=slice(self._data_arrays_xy_.time[int(split_threshold_i[0]*len(self._data_arrays_xy_.time))],self._data_arrays_xy_.time[int(split_threshold_i[1]*len(self._data_arrays_xy_.time))]))
    
    @property
    def test(self):
        return self._data_arrays_xy_.sel(time=slice(self._data_arrays_xy_.time[int(split_threshold_i[1]*len(self._data_arrays_xy_.time))],self._data_arrays_xy_.time[len(self._data_arrays_xy_.time)-1]))


    @property
    def ds(self):
        return self._data_arrays_xy_
    
