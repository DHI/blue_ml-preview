from typing import List, Dict, Union, Optional, Self

from blue_ml.timeseries import Timeseries


class BlueItem:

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
