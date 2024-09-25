from typing import List, Dict, Union, Optional, Self

from blue_ml.timeseries import Timeseries


class BlueItem:

    _sep: str = " @ "

    def __init__(self, variable: str, source: str, attrs: Optional[Dict] = None):

        self.variable = variable
        self.source = source
        self.name = self._generate_name(variable, source)
        self.set_attrs(attrs)

    def set_attrs(self, attrs: Dict):
        self.attrs = attrs

    @classmethod
    def from_timeseries_item(cls, ts: Timeseries, item: str) -> Self:
        variable, source = tuple(item.split(cls._sep))
        attrs = ts[item].attrs
        return cls(variable, source, attrs)

    def _generate_name(self, variable: str, source: str) -> str:
        """Generates a variable name for the Timeseries object"""
        return f"{variable}{self._sep}{source}"

    def update_item_name(
        self,
        suffix: Optional[str] = None,
        preffix: Optional[str] = None,
        appendix_sep: str = "_",
    ) -> str:

        variable, source = self.name.split(self._sep)

        if preffix:
            variable = f"{preffix}{appendix_sep}{variable}"
        if suffix:
            variable = f"{variable}{appendix_sep}{suffix}"

        return self._generate_name(variable, source)

    # TODO: transfer to Timeseries
    def copy_attributes_from(
        self,
        x: Timeseries,
        other_item: Self,
        unchanged: Optional[Union[str, List[str]]] = ["name"],
    ) -> Timeseries:

        if "__len__" not in dir(unchanged):
            unchanged = [unchanged]

        original_attributes = x[self.name].attrs
        new_attributes = x[other_item.name].attrs
        for attr in unchanged:
            new_attributes[attr] = original_attributes[attr]

        x.set_attrs({self.name: new_attributes})
        return x
