import mikeio


class MoodData:
    def __init__(self, filename: str, filedir: str, alias: str, is_local: bool):
        self.filename = filename
        self._filepath = filedir + filename
        self.alias = alias
        self.is_local = is_local

        self.data = None

    def read(self):
        self.data = mikeio.read(self._filepath)

    def data_as_array(self):

        assert self.data is not None, "No file has been read"

        data_xr = self.data.to_xarray().to_dataarray()
        data_xr.name = self.alias

        return data_xr
