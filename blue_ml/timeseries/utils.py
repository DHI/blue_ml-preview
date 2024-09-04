from typing import Dict, Union, List

from blue_ml.timeseries import Timeseries

def select_items_from_attrs(
    x: Timeseries, attr_equals: Dict[str, Union[str, List]]
):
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
    data_vars = x.names
    items = []
    # Loop through the variables in Timeseries
    for i in data_vars:
        # Loop through the attribute keys to compare
        for k, v in attr_equals.items():
            # Make sure we have a list
            if not isinstance(v, list):
                v = [v]
            # Loop through the list
            for vi in v:
                # Compare teh attribute of the variable to the value(s) specified
                if k in x._ds[i].attrs and vi == x._ds[i].attrs[k]:
                    # If found, save to list
                    items.append(i)
    return items