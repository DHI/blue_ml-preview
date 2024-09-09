# Hook for xarray to display the dataset as a blue_ml TimeSeries object

from xarray.core.formatting_html import (
    dim_section,
    coord_section,
    datavar_section,
    _get_indexes_dict,
    attr_section,
    _obj_repr,
    OrderedDict,
    format_dims,
    array_section,
    index_section,
)
from xarray.core.formatting import (
    render_human_readable_nbytes,
    _calculate_col_width,
    OPTIONS,
    pretty_print,
    dim_summary_limited,
    coords_repr,
    unindexed_dims_repr,
    data_vars_repr,
    _get_boolean_with_default,
    filter_nondefault_indexes,
    indexes_repr,
    attrs_repr,
    
)
from html import escape

def array_repr_html(tsi, key) -> str:
    arr = tsi.ts._ds[key]
    dims = OrderedDict((k, v) for k, v in zip(arr.dims, arr.shape))
    if hasattr(arr, "xindexes"):
        indexed_dims = arr.xindexes.dims
    else:
        indexed_dims = {}

    obj_type = f"blue_ml.{type(tsi).__name__}"
    arr_name = f"'{arr.name}'" if getattr(arr, "name", None) else ""

    header_components = [
        f"<div class='xr-obj-type'>{obj_type}</div>",
        f"<div class='xr-array-name'>{arr_name}</div>",
        format_dims(dims, indexed_dims),
    ]

    sections = [array_section(arr)]

    if hasattr(arr, "coords"):
        sections.append(coord_section(arr.coords))

    if hasattr(arr, "xindexes"):
        indexes = _get_indexes_dict(arr.xindexes)
        sections.append(index_section(indexes))

    sections.append(attr_section(arr.attrs))

    return _obj_repr(arr, header_components, sections)


def dataset_repr_html(ts) -> str:
    """xr.core.formatting_html"""
    ds = ts._ds

    obj_type = f"blue_ml.{type(ts).__name__}"

    header_components = [f"<div class='xr-obj-type'>{escape(obj_type)}</div>"]

    sections = [
        dim_section(ds),
        coord_section(ds.coords),
        datavar_section(ts.features._get_ds_subset(), name="Features"),
        datavar_section(ts.targets._get_ds_subset(), name="Targets"),
        # index_section(_get_indexes_dict(ds.xindexes)),
        attr_section(ds.attrs),
    ]

    return _obj_repr(ds, header_components, sections)


def dataset_repr(ts):
    ds = ts._ds

    nbytes_str = render_human_readable_nbytes(ds.nbytes)
    summary = [f"<blue_ml.{type(ts).__name__}> Size: {nbytes_str}"]

    col_width = _calculate_col_width(ds.variables)
    max_rows = OPTIONS["display_max_rows"]

    dims_start = pretty_print("Dimensions:", col_width)
    dims_values = dim_summary_limited(ds, col_width=col_width + 1, max_rows=max_rows)
    summary.append(f"{dims_start}({dims_values})")

    if ds.coords:
        summary.append(coords_repr(ds.coords, col_width=col_width, max_rows=max_rows))

    unindexed_dims_str = unindexed_dims_repr(ds.dims, ds.coords, max_rows=max_rows)
    if unindexed_dims_str:
        summary.append(unindexed_dims_str)

    summary.append(
        data_vars_repr(
            ts.features._get_ds_subset(),
            col_width=col_width,
            max_rows=max_rows,
            title="Features",
        )
    )

    summary.append(
        data_vars_repr(
            ts.targets._get_ds_subset(),
            col_width=col_width,
            max_rows=max_rows,
            title="Targets",
        )
    )

    display_default_indexes = _get_boolean_with_default(
        "display_default_indexes", False
    )
    xindexes = filter_nondefault_indexes(
        _get_indexes_dict(ds.xindexes), not display_default_indexes
    )
    if xindexes:
        summary.append(indexes_repr(xindexes, max_rows=max_rows))

    if ds.attrs:
        summary.append(attrs_repr(ds.attrs, max_rows=max_rows))

    return "\n".join(summary)
