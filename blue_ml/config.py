from typing import Any


class _CONFIG:
    __conf = {
        "variable_source_separator": " @ ",
        "strict_source_seperator": True,
    }
    __setters = ["variable_source_separator", "strict_source_seperator"]

    def __init__(self):
        for key in self.__conf.keys():
            setattr(self, key, self.__conf[key])

    def __getitem__(self, name: str):
        return self.__conf[name]

    def __setitem__(self, name: str, value: Any):
        if name in self.__setters:
            self.__conf[name] = value
        else:
            raise NameError("Name not accepted in set() method")

    def __repr__(self):
        return str(self.__conf)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self.__setters:
            self.__conf[name] = value
        else:
            raise NameError("Name not accepted in set() method")

    def __getattr__(self, name: str) -> Any:
        return self.__conf[name]


CONFIG = _CONFIG()
