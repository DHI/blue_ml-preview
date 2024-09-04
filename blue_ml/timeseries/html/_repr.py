_styles = (
    r"<head>",
    r'<meta name="viewport" content="width=device-width, initial-scale=1">',
    r"<style>",
    r".collapsible {",
    r"  background-color: #777;",
    r"  color: white;",
    # r'  font-weight: bold;',
    r"  cursor: pointer;",
    r"  padding: 2px 5px;",
    r"  width: 100%;",
    r"  border: none;",
    r"  text-align: left;",
    r"  outline: none;",
    r"  font-size: 15px;",
    r"}",
    # For attributes
    r".multiline {",
    r"    padding: 1px 10px;",
    r"    white-space: pre-wrap;",
    r"}",
    r".active, .collapsible:hover {",
    r"  background-color: #555;",
    r"}",
    r".collapsible:after {",
    r"  content: '\002B';",
    r"  color: white;",
    # r'  font-weight: bold;',
    r"  float: right;",
    r"  margin-left: 5px;",
    r"}",
    r".active:after {",
    r'  content: "\2212";',
    r"}",
    r".boxeditem {",
    r"    padding: 2px 5px;",
    r"    background-color: #ffffff;",
    r"    max-width: 700px;",
    # r'    opacity: .4;'
    # r'    color: #black;',
    # r'    font-size: 15px;'
    # r'    font-weight: bold;'
    r"    }",
    r".boxheader {",
    r"    color: black;",
    r"    font-size: 20px;"
    # r'    font-weight: bold;'
    r"    }",
    r".content {",
    r"  padding: 1px 10px;",
    r"  max-height: 0;",
    r"  overflow: hidden;",
    r"  transition: max-height 0.05s ease-out;",
    r"  background-color: #f1f1f1;",
    r"  color: black;",
    r"}",
    r"</style>",
    r"</head>",
)

_script = (
    r"<script>",
    r'var coll = document.getElementsByClassName("collapsible");',
    r"var i;",
    r"for (i = 0; i < coll.length; i++) {",
    r'coll[i].addEventListener("click", function() {',
    r'    this.classList.toggle("active");',
    r"    var content = this.nextElementSibling;",
    r"    if (content.style.maxHeight){",
    r"    content.style.maxHeight = null;",
    r"    } else {",
    r'    content.style.maxHeight = content.scrollHeight + "px";',
    r"    } ",
    r"});",
    r"}",
    r"</script>",
)


def multiline_box(str_out):

    str_out[0] = '<div class="multiline">' + str_out[0]
    str_out = str_out + ["</div>"]
    return str_out


def textlist_box(str_out):
    str_out = ['<div class="textlist">' + s + "</div>" for s in str_out]
    return str_out


def create_boxed_item(title, content, n=0):

    title_format = rf"<strong>{title}</strong> (n={n})"

    return (
        rf'<div class="boxeditem">',  # noqa: F541
        rf'<div class="boxheader">{title_format}</div>',
        *content,
        rf"</div>",  # noqa: F541
    )  # noqa: F541


def dict_to_collapsble_list(dct):
    collapsable_lst = ()
    for i, (n, tsi) in enumerate(dct.items()):
        # Setup attributes
        attrs = tsi.attrs.to_dict()
        attr_str = [f"<strong>{k}</strong>: {v}" for k, v in attrs.items()]
        attr_str = textlist_box(attr_str)

        # Title
        n_time = len(tsi.time)
        n_attrs = len(attrs)

        title_text = f"[{i}] {n} time:{n_time}  attrs: {n_attrs}"

        # Create item
        collapsable = (
            rf'<button class="collapsible">{title_text}</button>',
            r'<div class="content">',
            *attr_str,
            rf"</div>",  # noqa: F541
        )
        collapsable_lst = collapsable_lst + collapsable

    return collapsable_lst


def repr_time(ts):
    if ts.is_time_valid:
        time0 = rf'<font color="black"> {ts.time[0]} - {ts.time[-1]} </font>'
        time = textlist_box([time0])
    else:
        time0 = rf'<font color="black"> {ts.time[0]} - {ts.time[-1]} (joint)</font>'
        time1 = (
            rf'<font color="grey"> {ts._time_all[0]} - {ts._time_all[-1]} (all) </font>'
        )
        time = textlist_box([time0, time1])
    time_html = create_boxed_item("Time", time, n=len(ts._time_all))
    return time_html


def repr_features(ts):
    if len(ts._data_vars_features) > 0:
        features_html = create_boxed_item(
            "Features",
            dict_to_collapsble_list(ts._data_vars_features),
            n=len(ts._data_vars_features),
        )
        return features_html
    else:
        return create_boxed_item("Features", "", n=0)


def repr_labels(ts):
    if len(ts._data_vars_labels) > 0:
        labels_html = create_boxed_item(
            "Labels",
            dict_to_collapsble_list(ts._data_vars_labels),
            n=len(ts._data_vars_labels),
        )
        return labels_html
    else:
        return create_boxed_item("Labels", "", n=0)


def _repr_html_(ts):
    return _styles + _script + repr_time(ts) + repr_features(ts) + repr_labels(ts)
