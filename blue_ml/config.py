from typing import Any


class _CONFIG:
    # Defaults - only these could be set
    __conf = {
        "variable_source_separator": " @ ",
        "strict_source_separator": True,  # Fixed typo: seperator -> separator
        "allow_invalid_timeseries": True,
        "supress_warnings": False,
    }

    def __init__(self):
        for key in self.__conf.keys():
            setattr(self, key, self.__conf[key])

    def __getitem__(self, name: str):
        return getattr(self, name)

    def __setitem__(self, name: str, value: Any):
        if name in self.__conf.keys():
            super().__setattr__(name, value)
        else:
            raise NameError(f"'{name}' is not a valid configuration property")

    def __repr__(self):
        return str(self.__dict__)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self.__conf.keys():
            super().__setattr__(name, value)
        else:
            raise NameError(f"'{name}' is not a valid configuration property")

    # Add explicit type annotations for the dynamic attributes
    # This helps type checkers understand what attributes exist
    variable_source_separator: str
    strict_source_separator: bool
    allow_invalid_timeseries: bool
    supress_warnings: bool


CONFIG = _CONFIG()
