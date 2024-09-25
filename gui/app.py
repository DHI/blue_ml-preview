import os
import mikeio
import tempfile
import datetime

import numpy as np
import pandas as pd
import modelskill as ms
import streamlit as st

import matplotlib.pyplot as plt

from streamlit_sortables import sort_items

from typing import Tuple

from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.transforms import AppliedFunction, ReplaceZerosWithValue, DecomposeDirections
from blue_ml.timeseries.pipeline import BluePipeline
from blue_ml.timeseries.preprocessing.utils import fill_gaps_with_darts
from blue_ml.timeseries.preprocessing import Dfs0DataSet, DatasetCollection, BlueItem
from blue_ml.machinelearning.architectures import NumericalModelResults, BlueLinearModel, BlueRidge

from blue_ml.analysis.plotting import plot_smooth_curve


pd.options.plotting.backend = "plotly"


transformations_catalog = {
    "Transform radians to degrees": AppliedFunction(func=np.deg2rad, attr_equals={"eumUnit": mikeio.EUMUnit.degree}),
    "Remove zeros": ReplaceZerosWithValue(
        attr_equals={"eumType": mikeio.EUMType.Significant_wave_height},
    ),
    "Decompose directions to (X, Y)": DecomposeDirections(
        attr_equals={
            "eumType": [
                mikeio.EUMType.Wave_direction,
                mikeio.EUMType.Mean_Wave_Direction,
                mikeio.EUMType.Wind_Direction,
                mikeio.EUMType.Current_Direction,
            ]
        }
    ),
}


def get_path_from_uploaded_file(uploaded_file) -> os.PathLike:
    temp_dir = tempfile.mkdtemp()
    path = os.path.join(temp_dir, uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getvalue())
    hacky_filedir = str(path)[: -len(uploaded_file.name)]

    return hacky_filedir


# Function to load and display multiple CSV files
def load_dfs0_files(uploaded_files):
    datasets = []
    for uploaded_file in uploaded_files:
        try:
            path = get_path_from_uploaded_file(uploaded_file)
            mdi = Dfs0DataSet(filename=uploaded_file.name, filedir=path)
            mdi.read()
            datasets.append(mdi)
        except Exception as e:
            st.error(f"Error loading {uploaded_file.name}: {str(e)}")

    st.session_state.datasets = datasets


def load_variable_names():
    model_alias = [m.alias for m in st.session_state.datasets]
    st.session_state.names["target"]["source"] = st.radio(label="Select target data set", options=model_alias)
    st.session_state.names["others"]["source"] = [
        m for m in model_alias if m != st.session_state.names["target"]["source"]
    ]


def create_matched_results(ts: Timeseries):
    assert len(ts.targets.names) == 1, "This workflow only accepts univariate targets"
    target_item_label = ts.targets.names[0]
    return pd.DataFrame(
        {
            target_item_label: ts.targets._ds[target_item_label].values,
        }
    )


def plot_model_comparison(comparer, models_to_compare, fig_height: int = 4):
    n_models_to_compare = len(models_to_compare)
    fig_width = n_models_to_compare * fig_height
    fig, axs = plt.subplots(1, n_models_to_compare, figsize=(fig_width, fig_height), sharey=True)
    for i, m in enumerate(models_to_compare):
        if n_models_to_compare > 1:
            comparer.sel(model=m).plot.scatter(ax=axs[i])
        else:
            comparer.sel(model=m).plot.scatter(ax=axs)
    return fig


def add_candidate_model():
    st.session_state.candidates.append({"family": None, "name": None, "us_rfecv": None})


def remove_candidate_model(index):
    model_name = st.session_state.candidates[index]["name"]
    if model_name in st.session_state.results.columns:
        st.session_state.results.drop(columns=[model_name], inplace=True)
    if len(st.session_state.candidates) > 0:
        st.session_state.candidates.pop(index)


def get_plotly_chart_x_bounds(chart_details) -> Tuple[pd.Timestamp, pd.Timestamp]:
    box_selection = chart_details["selection"]["box"]
    assert len(box_selection) == 1, "Invalid selection"
    box_selection = box_selection[0]
    selected_datetime_range = [pd.Timestamp(ts) for ts in box_selection["x"]]
    return min(selected_datetime_range), max(selected_datetime_range)


candidate_model_families = ["Linear model", "Ridge regression"]
candidate_matrix_column_labels = ["Family", "Name", "Use RFECV"]
new_target_name = "target"

all_metrics = ["bias", "rmse", "urmse", "mae", "mape", "cc", "si", "r2"]


# FRAGMENTS
@st.fragment()
def exploration(ts):
    st.subheader(
        "Exploration",
        help="The exploration is limited to 6 months if the selection period is longer than that.",
    )
    n_hours_halfyear = 4335
    if ts.n_time <= n_hours_halfyear:
        ts0_exploration = ts.copy()
    else:
        ini_exploration_period = ts.time.min().to_pydatetime()
        end_exploration_period = ini_exploration_period + datetime.timedelta(hours=n_hours_halfyear)
        exploration_time_range = pd.date_range(ini_exploration_period, end_exploration_period, freq="h")
        ts0_exploration = ts.sel(time=exploration_time_range)

    eum_type_map = {
        name: ts0_exploration.features[name].attrs["eumType"].name.replace("_", " ")
        for name in ts0_exploration.features.names
    }
    fig_target = ts0_exploration.targets.to_dataframe().plot()
    fig_target.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
    st.markdown("#### Targets")
    st.plotly_chart(fig_target)
    features_as_df = ts0_exploration.features.to_dataframe()
    features_as_df.columns = pd.MultiIndex.from_tuples(
        [tuple([eum_type_map[col]] + [col]) for col in features_as_df.columns],
        names=("eum_type", "variable"),
    )
    features_as_df = features_as_df.sort_index(axis=1)
    eum_types = list(features_as_df.columns.get_level_values(level=0).drop_duplicates())
    st.markdown("#### Features")
    tabs = st.tabs(eum_types)
    # TODO: make better analysis tab since this might be too resource consuming
    for eum_type, tab in zip(eum_types, tabs):
        fig = features_as_df[eum_type].plot()
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
            ),
        )
        tab.plotly_chart(fig)


@st.fragment
def set_baseline(train, validation):
    st.subheader("Setting a baseline")
    baseline_source_name = st.radio(
        label="Select global reference model", options=st.session_state.names["others"]["source"]
    )
    baseline_as_mikeio_ds = [m.data for m in st.session_state.datasets if m.alias == baseline_source_name][0]
    vars_in_baseline = [i.name for i in baseline_as_mikeio_ds.items]
    baseline_varname = st.selectbox(label="Select baseline variable", options=vars_in_baseline)
    baseline_item = BlueItem(baseline_varname, baseline_source_name)
    new_baseline_name = st.text_input(label="Set baseline name", value="baseline")
    global_model = NumericalModelResults(item=baseline_item.name)
    global_model.fit(series=train)  # In this case, this does nothing
    st.session_state.results = create_matched_results(validation)
    st.session_state.results[new_baseline_name] = global_model.predict(series=validation)


@st.fragment
def candidate_models_definition():
    st.subheader("Choosing model candidates")
    n_cols = len(candidate_matrix_column_labels) + 1
    st.button(label="Add model candidate", on_click=add_candidate_model)
    if len(st.session_state.candidates) > 0:
        for i, candidate in enumerate(st.session_state.candidates):
            cols = st.columns(n_cols)
            with cols[0]:
                candidate["family"] = st.selectbox(
                    label="Architecture", options=candidate_model_families, key=f"family_{i}"
                )
            with cols[1]:
                candidate["name"] = st.text_input(label="Label", value=None, key=f"params_{i}")
            with cols[2]:
                candidate["use_rfecv"] = st.checkbox(label="Use RFECV", value=False, key=f"name_{i}")
            with cols[-1]:
                if st.button("Remove candidate", key=f"remove_{i}"):
                    remove_candidate_model(i)
                    st.rerun(scope="fragment")
    else:
        st.text("No model candidates yet.")


@st.fragment
def fit_candidates(train, validation):
    for candidate in st.session_state.candidates:
        name = candidate["name"]
        family = candidate["family"]
        use_rfecv = candidate["use_rfecv"]
        if name is not None:
            if family == "Linear model":
                architecture = BlueLinearModel
            elif family == "Ridge regression":
                architecture = BlueRidge

            model_i = architecture(use_rfecv=use_rfecv)
            model_i.fit(series=train)

            st.session_state.results[name] = model_i.predict(series=validation)


@st.fragment
def show_results():
    st.subheader("""Results""")
    # TODO: Improve this if statement
    if st.session_state.results.shape[1] <= 2:  # Meaning that there are only observations and baseline columns
        st.text("No results to show.")
    else:
        st.session_state.results.rename(
            columns={st.session_state.names["target"]["item"]: new_target_name}, inplace=True
        )
        model_names = [name for name in st.session_state.results.columns if name != new_target_name]
        cmp = ms.from_matched(st.session_state.results, mod_items=model_names, obs_item=new_target_name)
        sk = cmp.skill(by=["model"], metrics=all_metrics)
        fig1 = plot_model_comparison(cmp, model_names, fig_height=6)
        fig2 = plot_smooth_curve(st.session_state.results, ref_item_label=new_target_name, return_fig=True)
        st.dataframe(sk.to_dataframe().reset_index().style, hide_index=True)
        st.pyplot(fig1)
        st.pyplot(fig2)


def app():

    if "candidates" not in st.session_state:
        st.session_state.candidates = []
    if "names" not in st.session_state:
        st.session_state.names = {"target": {"source": None, "item": None}, "others": {"source": None, "item": None}}

    st.set_page_config(layout="wide")
    st.sidebar.image("./images/logo.svg")
    uploaded_files = st.sidebar.file_uploader("Choose files", accept_multiple_files=True, type=["dfs0"])
    if uploaded_files:
        st.sidebar.write(f"{len(uploaded_files)} file(s) uploaded.")
        load_dfs0_files(uploaded_files)

        st.header("Data selection")
        load_variable_names()

        if st.session_state.names["target"]["source"]:
            target_as_mikeio_ds = [
                m.data for m in st.session_state.datasets if m.alias == st.session_state.names["target"]["source"]
            ][0]
            vars_in_target = [i.name for i in target_as_mikeio_ds.items]
            target_variable = st.selectbox(label="Select target variable", options=vars_in_target)
            st.session_state.names["target"]["item"] = BlueItem(
                target_variable, st.session_state.names["target"]["source"]
            ).name
            if target_variable:
                collection = DatasetCollection()
                collection.read_from_list(st.session_state.datasets)
                ts0 = collection.compile_as_timeseries(
                    target_variable=target_variable,
                    target_filename=st.session_state.names["target"]["source"],
                )
                st.subheader("Gaps")
                gaps_summary = ts0.gaps().describe(percentiles=[0.5, 0.95, 0.99])[["gap_size"]].T.round(1)
                st.dataframe(gaps_summary)
                plotly_chart_details = st.plotly_chart(ts0.plot.gaps(), selection_mode="box", on_select="rerun")
                try:
                    min_datetime, max_datetime = get_plotly_chart_x_bounds(plotly_chart_details)
                except AssertionError:
                    min_datetime, max_datetime = ts0.time.min(), ts0.time.max()
                # TODO: validate timestamp formatting is robust
                ini_date = f"{min_datetime.month}-{min_datetime.day}-{min_datetime.year}"
                end_date = f"{max_datetime.month}-{max_datetime.day}-{max_datetime.year}"
                ts0_sliced = ts0.sel(time=slice(ini_date, end_date))
                ts0_sliced = fill_gaps_with_darts(ts0_sliced, freq="h")

                exploration(ts0_sliced)
                st.divider()

                st.header("Data processing")
                with st.expander("Copy item attributes to target"):
                    origin_source_name = st.radio("Select origin model", st.session_state.names["others"]["source"])
                    origin_as_mikeio_ds = [m.data for m in st.session_state.datasets if m.alias == origin_source_name][
                        0
                    ]
                    vars_in_other = [i.name for i in origin_as_mikeio_ds.items]
                    baseline_varname = st.selectbox(label="Select target variable", options=vars_in_other)
                    if st.button(label="Copy"):
                        target_item = BlueItem.from_timeseries_item(
                            ts0_sliced, st.session_state.names["target"]["item"]
                        )
                        baseline_item = BlueItem(baseline_varname, origin_source_name)
                        ts0_sliced = target_item.copy_attributes_from(
                            x=ts0_sliced,
                            other_item=baseline_item,
                        )
                        st.text("Item attributes have been copied!")

                st.subheader("Transformations")
                all_transformation_labels = list(transformations_catalog.keys())
                st.text(" Select transformations")
                selected_transformations = st.multiselect(
                    label="", options=all_transformation_labels, default=all_transformation_labels
                )
                st.text(" Sort transformations (starts on top)")
                if selected_transformations:
                    sorted_transformations = sort_items(selected_transformations, direction="vertical")
                    bp = BluePipeline([(label, transformations_catalog[label]) for label in sorted_transformations])
                    bp.fit(ts0_sliced)
                    ts_model = bp.transform(ts0_sliced)
                st.divider()

                st.header("Modelling")
                col1, col2 = st.columns(2)
                with col1:
                    train_frac = st.number_input(
                        "Enter training fraction", value=0.8, min_value=0.0, max_value=1.0, format="%.2f"
                    )
                with col2:
                    val_frac = st.number_input(
                        "Enter validation fraction", value=0.2, min_value=0.0, max_value=1.0, format="%.2f"
                    )
                train_test_split = [(1 - val_frac) * train_frac, train_frac]
                ts_train, ts_val, ts_test = ts_model.split(train_test_split)

                set_baseline(ts_train, ts_val)
                candidate_models_definition()
                if st.button(label="Fit", key="candidates_fit_button", type="primary"):
                    fit_candidates(ts_train, ts_val)
                show_results()

    else:
        st.write("No dfs0 files uploaded yet.")


app()
