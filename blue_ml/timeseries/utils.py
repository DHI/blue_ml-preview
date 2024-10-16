from typing import Dict, Union, List

from blue_ml.timeseries import Timeseries


# Can be replaced by Timeseries.get_item_names_from_attrs across the codebase
def select_items_from_attrs(x: Timeseries, attr_equals: Dict[str, Union[str, List]]):
    """For a given Timeseries object, select the items that have the specified attributes

    Parameters
    ----------
    x : Timeseries
        Timeseries instance
    attr_equals : dict of str:str or str:list of str
        All items with attribute attr_equals.key == attr_equals.value will be converted.
        For more than one key-value pair or key-list pair, the union (i.e. all) of the matching items will be converted.

    Returns
    -------
    items : list of str
        List of matching items
    """
    return x.get_item_names_from_attrs(**attr_equals)
