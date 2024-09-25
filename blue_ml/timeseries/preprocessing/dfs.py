import os
import re
import mikeio

import numpy as np

from typing import List, Dict, Optional, Callable, Tuple

from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.preprocessing.items import BlueItem


class Dfs0Dataset:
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


class DatasetCollection:
    def __init__(self, alias_generator: Optional[Callable] = None):
        self.alias_generator = alias_generator
        self.datasets = []

    def read_from_directory(
        self,
        datapath: os.PathLike,
    ):
        dfs0_filenames = [fn for fn in os.listdir(datapath) if fn[-4:] == "dfs0"]

        mood_datasets = []
        for filename in dfs0_filenames:
            mdi = Dfs0Dataset(filename=filename, filedir=datapath, alias_generator=self.alias_generator)
            mdi.read()
            mood_datasets.append(mdi)

        self.datasets = mood_datasets

    def read_from_list(
        self,
        list_of_datasets: List[Dfs0Dataset],
    ):
        self.datasets = list_of_datasets

    def compile_as_timeseries(
        self,
        target_filename: str,
        target_variable: str,
    ) -> Timeseries:
        # TODO: expand for multiple target variables

        def write_alias(filename: str):
            if self.alias_generator is None:
                return filename
            else:
                return self.alias_generator(filename)

        def renamer_dict(md: Dfs0Dataset) -> Dict:
            variable_names = md.data.names
            item_names = [BlueItem(varname, write_alias(md.filename)).name for varname in variable_names]
            return {key: value for key, value in zip(variable_names, item_names)}

        def set_target_dataset(
            datasets: List[Dfs0Dataset],
        ) -> Tuple[Dfs0Dataset, List[Dfs0Dataset]]:

            is_reference = [md.filename == target_filename for md in datasets]

            assert sum(is_reference) == 1, "There needs to be exactly one target dataset"
            idx_ref = np.where(is_reference)[0][0]

            target_mds = datasets[idx_ref]
            other_mds = np.delete(datasets, idx_ref)

            return target_mds, other_mds

        target_mds, global_mds = set_target_dataset(self.datasets)

        # We select only the target variable.
        # Also, we rename since Timeseries class will raise issues when variables have the same name
        source_name = write_alias(target_filename)
        target_item = BlueItem(target_variable, source_name)
        target_mds.data = target_mds.data[target_variable]._to_dataset().rename({target_variable: target_item.name})
        # Add global features
        ts0 = Timeseries(
            features=global_mds[0].data.rename(renamer_dict(global_mds[0])),
            targets=target_mds.data,
        )
        for md in global_mds[1:]:
            ts0.add_feature(md.data.rename(renamer_dict(md)))

        return ts0
