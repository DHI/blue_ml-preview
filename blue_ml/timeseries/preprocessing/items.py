from typing import Dict, Optional, Self


class BlueItem:

    _SEP: str = " @ "

    def __init__(self, variable: str, source: str, attrs: Optional[Dict] = None):

        self.variable = variable
        self.source = source
        self.name = self._generate_name(variable, source)
        self.set_attrs(attrs)

    def set_attrs(self, attrs: Dict):
        self.attrs = attrs

    @classmethod
    def from_name_and_attrs(cls, name: str, attrs: Optional[Dict] = None) -> Self:
        variable, source = tuple(name.split(cls._SEP))
        return cls(variable, source, attrs)

    def _generate_name(self, variable: str, source: str) -> str:
        """Generates a variable name for the Timeseries object"""
        return f"{variable}{self._SEP}{source}"

    def update_name(
        self,
        suffix: Optional[str] = None,
        preffix: Optional[str] = None,
        appendix_sep: str = "_",
    ) -> str:

        variable, source = self.name.split(self._SEP)

        if preffix:
            variable = f"{preffix}{appendix_sep}{variable}"
        if suffix:
            variable = f"{variable}{appendix_sep}{suffix}"

        return self._generate_name(variable, source)
