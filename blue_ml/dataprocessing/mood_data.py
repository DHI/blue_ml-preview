import mikeio
import re

from typing import Tuple


class MoodData:
    def __init__(self, filename: str, filedir: str, alias: str, is_local: bool):
        self.filename = filename
        self._filepath = filedir + filename
        self.alias = alias
        self.is_local = is_local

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
