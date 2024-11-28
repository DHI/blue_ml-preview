import sys

if sys.version_info < (3, 11):  # Self is not available in typing module before 3.11
    from typing_extensions import Self
else:
    from typing import Self
from typing import Dict, Optional, Tuple

from blue_ml.config import CONFIG


class BlueItem:

    def __init__(self, variable: str, source: str, attrs: Optional[Dict] = None):

        self.variable = variable
        self.source = source
        self.name = self._generate_name(variable, source)
        self.set_attrs(attrs)

    def set_attrs(self, attrs: Dict):
        self.attrs = attrs

    @classmethod
    def from_name_and_attrs(cls, name: str, attrs: Optional[Dict] = None) -> Self:
        if CONFIG.strict_source_seperator:
            variable, source = tuple(name.split(CONFIG.variable_source_separator))
        else:
            variable = name
            source = None
        return cls(variable, source, attrs)

    def _generate_name(self, variable: str, source: str) -> str:
        """Generates a variable name for the Timeseries object"""
        if CONFIG.strict_source_seperator:
            return f"{variable}{CONFIG.variable_source_separator}{source}"
        else:
            return variable

    def update_name(
        self,
        suffix: Optional[str] = None,
        preffix: Optional[str] = None,
        appendix_sep: str = "_",
    ) -> str:

        variable, source = self.get_variable_and_source()

        if preffix:
            variable = f"{preffix}{appendix_sep}{variable}"
        if suffix:
            variable = f"{variable}{appendix_sep}{suffix}"

        return self._generate_name(variable, source)

    def get_variable_and_source(self) -> Tuple[str, str]:
        if CONFIG.strict_source_seperator:
            return self.name.split(CONFIG.variable_source_separator)
        else:
            return self.name, ""

    def __str__(self):
        return self._generate_name(self.variable, self.source)

    def __repr__(self):
        return "'" + self.__str__() + "'"

    def __eq__(self, other):
        return self.__str__() == other

    def __hash__(self):
        return hash(self.__str__())
