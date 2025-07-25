from typing import Any


class _CONFIG:
    # Defaults
    __conf = {
        "variable_source_separator": " @ ",
        "strict_source_seperator": True,
        "allow_invalid_timeseries": True,
        "supress_warnings": False,
    }
    # Only these can be set
    __setters = ["variable_source_separator", "strict_source_seperator"]

    def __init__(self):
        for key in self.__conf.keys():
            setattr(self, key, self.__conf[key])

    def __getitem__(self, name: str):
        return getattr(self, name)

    def __setitem__(self, name: str, value: Any):
        if name in self.__setters:
            super().__setattr__(name, value)
        else:
            raise NameError("Name not accepted in set() method")

    def __repr__(self):
        return str(self.__dict__)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)


CONFIG = _CONFIG()
