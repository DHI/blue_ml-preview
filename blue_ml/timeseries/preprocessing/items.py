import sys

if sys.version_info < (3, 11): # Self is not available in typing module before 3.11
    from typing_extensions import Self
else:
    from typing import Self
from typing import Dict, List, Optional, Union

from blue_ml.config import CONFIG
from blue_ml.timeseries import Timeseries


class BlueItem:

    def __init__(self, variable: str, source: str, attrs: Optional[Dict] = None):

        self.variable = variable
        self.source = source
        self.name = self._generate_name(variable, source)
        self.set_attrs(attrs)

    def set_attrs(self, attrs: Dict):
        self.attrs = attrs

    @classmethod
    def from_timeseries_item(cls, ts: Timeseries, item: str) -> Self:
        variable, source = tuple(item.split(CONFIG.variable_source_separator))
        attrs = ts[item].attrs
        return cls(variable, source, attrs)

    def _generate_name(self, variable: str, source: str) -> str:
        """Generates a variable name for the Timeseries object"""
        return f"{variable}{CONFIG.variable_source_separator}{source}"
    
    def __str__(self):
        return self._generate_name(self.variable, self.source)
    
    def __repr__(self):
        return "'"+self.__str__()+"'"
    
    def __eq__(self,other):
        return self.__str__() == other
    
    def __hash__(self):
        return hash(self.__str__())

    def update_item_name(
        self,
        suffix: Optional[str] = None,
        preffix: Optional[str] = None,
        appendix_sep: str = "_",
    ) -> str:

        variable, source = self.name.split(CONFIG.variable_source_separator)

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
