import os
import re
import mikeio

import numpy as np
import xarray as xr

from typing import List, Dict, Union, Optional, Callable, Tuple, Self

from darts import TimeSeries as DartsTimeSeries
from darts.utils.missing_values import fill_missing_values

from blue_ml.timeseries import Timeseries


class MoodItem:

    _sep_symbol: str = "@"

    def __init__(self, variable: str, source: str, attrs: Optional[Dict] = None):
        self._sep = f" {self._sep_symbol} "
        self.name = self._name_generator(variable, source)
        self.set_attrs(attrs)

    def set_attrs(self, attrs: Dict):
        self.attrs = attrs

    @classmethod
    def from_timeseries_item(cls, ts: Timeseries, item: str) -> Self:
        variable, source = tuple(item.split(cls._sep))
        attrs = ts[item].attrs

        return cls(variable, source, attrs)

    def _name_generator(self, variable: str, source: str) -> str:
        """Generates a variable name for the Timeseries object"""
        return f"{variable}{self._sep}{source}"

    def update_item_name(
        self,
        suffix: Optional[str] = None,
        preffix: Optional[str] = None,
        appendix_sep: str = "_",
    ) -> str:

        variable, source = self.name.split(self._sep)

        new_var_name = variable
        if preffix:
            new_var_name = f"{preffix}{appendix_sep}{new_var_name}"
        if suffix:
            new_var_name = f"{new_var_name}{appendix_sep}{suffix}"

        return self._name_generator(new_var_name, source)

    def copy_attributes_from(
        self,
        x: Timeseries,
        from_item: str,
        unchanged: Optional[Union[str, List[str]]] = ["name"],
    ) -> Timeseries:

        if "__len__" not in dir(unchanged):
            unchanged = [unchanged]

        original_attributes = self.attrs
        new_attributes = x[from_item].attrs
        for attr in unchanged:
            new_attributes[attr] = original_attributes[attr]

        x.set_attrs({self.name: new_attributes})
        return x


class _MoodDataSet:
    def __init__(self, filename: str, filedir: str, alias_generator: Optional[Callable] = None):
        self.filename = filename
        self._filepath = filedir + filename
        if alias_generator is not None:
            self.alias = alias_generator(filename)
        else:
            self.alias = filename

        self.data: mikeio.Dataset = None
        self.coords: Tuple[float, float] = None

    def read(self):
        self.data = mikeio.read(self._filepath)
        self.coords = self.find_coords(self.filename)  # (Longitude, Latitude)

    def data_as_array(self):
        assert self.data is not None, "No file has been read"

        data_xr = self.data.to_xarray().to_dataarray()
        data_xr.name = self.alias

        return data_xr

    @staticmethod
    def find_coords(dfs0_filename: str) -> Tuple[float, float]:
        """Function that returns the coordinates included in a dfs0 file name.
        The function assumes that the coordinates are the first two consecutive float numbers
        (separated by an "_") that are found on the title. The order is (longitude, latitude)

        Parameters
        ----------
        input_string : _type_
            _description_

        Returns
        -------
        _type_
            _description_
        """
        parts = dfs0_filename.split("_")
        # Regex pattern to match floats
        float_pattern = re.compile(r"^-?\d*\.\d+$")
        lon_lat = []
        for i in range(len(parts) - 1):
            if float_pattern.match(parts[i]) and float_pattern.match(parts[i + 1]):
                lon_lat.append(float(parts[i]))
                lon_lat.append(float(parts[i + 1]))
                break

        return tuple(lon_lat)


class _MoodEnsemble:
    def __init__(self, alias_generator: Optional[Callable] = None):
        self.alias_generator = alias_generator
        self.datasets = []

    def read_from_directory(
        self,
        datapath: os.PathLike,
    ) -> List[_MoodDataSet]:
        dfs0_filenames = [fn for fn in os.listdir(datapath) if fn[-4:] == "dfs0"]

        mood_datasets = []
        for filename in dfs0_filenames:
            mdi = _MoodDataSet(filename=filename, filedir=datapath, alias_generator=self.alias_generator)
            mdi.read()
            mood_datasets.append(mdi)

        self.datasets = mood_datasets

    def compile_as_timeseries(
        self,
        target_filename: str,
        target_variable: str,
    ) -> Timeseries:
        # TODO: expand for multiple target variables

        def renamer_dict(md: _MoodDataSet) -> Dict:
            variable_names = md.data.names
            item_names = [MoodItem(varname, self.alias_generator(md.filename)).name for varname in variable_names]
            # item_names = [base_item_name_gen(varname, md.filename, self.alias_generator) for varname in variable_names]
            return {key: value for key, value in zip(variable_names, item_names)}

        def set_target_dataset(
            datasets: List[_MoodDataSet],
        ) -> Tuple[_MoodDataSet, List[_MoodDataSet]]:

            is_reference = [md.filename == target_filename for md in datasets]

            assert sum(is_reference) == 1, "There needs to be exactly one target dataset"
            idx_ref = np.where(is_reference)[0][0]

            target_mds = datasets[idx_ref]
            other_mds = np.delete(datasets, idx_ref)

            return target_mds, other_mds

        target_mds, global_mds = set_target_dataset(self.datasets)

        # We select only the target variable.
        # Also, we rename since Timeseries class will raise issues when variables have the same name
        target_item_name = MoodItem(target_variable, self.alias_generator(target_filename)).name
        # target_item_name = base_item_name_gen(target_variable, target_mds.filename, self.alias_generator)
        target_mds.data = target_mds.data[target_variable]._to_dataset().rename({target_variable: target_item_name})
        # Add global features
        ts0 = Timeseries(
            features=global_mds[0].data.rename(renamer_dict(global_mds[0])),
            targets=target_mds.data,
        )
        for md in global_mds[1:]:
            ts0.add_feature(md.data.rename(renamer_dict(md)))

        return ts0


def fill_gaps_with_darts(ts: Timeseries, freq: str) -> Timeseries:

    def fill_gaps_of_view(tsview: Timeseries) -> xr.Dataset:
        datavars = tsview.names
        attributes = {var: tsview._ds[var].attrs for var in datavars}

        dts = DartsTimeSeries.from_dataframe(tsview.to_dataframe(), fill_missing_dates=True, freq=freq)
        dts = fill_missing_values(dts)

        ds = xr.Dataset.from_dataframe(dts.pd_dataframe())
        for var in datavars:
            ds[var].attrs = attributes[var]

        return ds

    filled_features = fill_gaps_of_view(ts.features)
    filled_targets = fill_gaps_of_view(ts.targets)

    return Timeseries(targets=filled_targets, features=filled_features)
