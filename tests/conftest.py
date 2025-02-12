import numpy as np
import pandas as pd
import xarray as xr
from pytest import fixture
from blue_ml import Timeseries
from blue_ml.config import CONFIG

CONFIG.strict_source_seperator = False


@fixture
def ndarray_10x3() -> np.ndarray:
    return np.array(
        [
            [-1.49796895, -0.82252252, 0.56092472],
            [1.43611491, -0.2366756, -0.63404934],
            [-1.96286255, -0.72775796, 0.172994],
            [-0.56163911, 0.6383093, -2.09163152],
            [-1.12476972, -0.66458688, -1.082212],
            [1.4231579, -1.15483583, -2.57979504],
            [-0.50123553, 0.02911872, -0.43260534],
            [-2.91320962, -0.99827736, -1.64782989],
            [0.60246753, -0.13896486, 1.22451204],
            [0.3999399, 0.06955294, -0.67482889],
        ]
    )


@fixture
def ndarray_10x3_with_nan() -> np.ndarray:
    return np.array(
        [
            [-1.49796895, -0.82252252, 0.56092472],
            [1.43611491, -0.2366756, -0.63404934],
            [np.nan, -0.72775796, 0.172994],
            [-0.56163911, 0.6383093, -2.09163152],
            [-1.12476972, -0.66458688, -1.082212],
            [1.4231579, -1.15483583, -2.57979504],
            [-0.50123553, 0.02911872, -0.43260534],
            [-2.91320962, np.nan, -1.64782989],
            [0.60246753, -0.13896486, 1.22451204],
            [0.3999399, 0.06955294, np.nan],
        ]
    )


@fixture
def ndarray_10x2() -> np.ndarray:
    return np.array(
        [
            [0.33019397, 0.30340872],
            [0.75027445, 0.74989424],
            [0.17125148, 0.79242498],
            [0.31267951, 0.17735587],
            [0.75625196, 0.23994429],
            [0.8378695, 0.13579609],
            [0.91978313, 0.6807021],
            [0.6967083, 0.19694819],
            [0.9729749, 0.95808924],
            [0.04395194, 0.59430647],
        ]
    )


@fixture
def ndarray_100x3() -> np.ndarray:
    return np.array(
        [
            [0.31678514, 0.65795155, 0.62165997],
            [0.87494626, 0.33060508, 0.56079101],
            [0.82109544, 0.37243566, 0.79940622],
            [0.10759137, 0.73572969, 0.7346453],
            [0.12344477, 0.38695403, 0.75328486],
            [0.60007726, 0.62507867, 0.95555349],
            [0.25203983, 0.26568936, 0.79134275],
            [0.54805872, 0.21242669, 0.86557947],
            [0.26965499, 0.54473543, 0.02773053],
            [0.45528146, 0.7230319, 0.40752473],
            [0.26166998, 0.84920739, 0.95013192],
            [0.23940492, 0.5597302, 0.72582881],
            [0.81310919, 0.00306161, 0.54495186],
            [0.62922074, 0.9686485, 0.01312613],
            [0.2762424, 0.91839177, 0.59664561],
            [0.05972033, 0.38970533, 0.71503515],
            [0.91661507, 0.55752395, 0.15965405],
            [0.96980861, 0.71677842, 0.98686816],
            [0.27802155, 0.20230016, 0.5310699],
            [0.08243042, 0.08294406, 0.38433724],
            [0.26161364, 0.00672395, 0.57198541],
            [0.46290871, 0.14640945, 0.2922243],
            [0.03577709, 0.32589965, 0.59702072],
            [0.2185664, 0.67972921, 0.32479505],
            [0.30768978, 0.49807228, 0.03235037],
            [0.23988267, 0.62636813, 0.73900093],
            [0.09401144, 0.78093793, 0.86208948],
            [0.65847081, 0.6549433, 0.0874012],
            [0.58559662, 0.49408028, 0.95181815],
            [0.57762353, 0.31459873, 0.96712368],
            [0.64870635, 0.23313705, 0.66664181],
            [0.95663779, 0.14485652, 0.05731766],
            [0.19826377, 0.21723603, 0.7176857],
            [0.62668394, 0.06401045, 0.88293604],
            [0.53217061, 0.7741381, 0.74933944],
            [0.7597646, 0.05050024, 0.34543792],
            [0.37143423, 0.89658309, 0.3207283],
            [0.36137035, 0.27502723, 0.01588218],
            [0.93600798, 0.32696811, 0.78458622],
            [0.34639343, 0.37382474, 0.33870714],
            [0.30983555, 0.19419699, 0.20711913],
            [0.69048594, 0.39204718, 0.63244066],
            [0.5740542, 0.84110787, 0.06321923],
            [0.59203488, 0.15974695, 0.97347452],
            [0.51221802, 0.1751244, 0.15412697],
            [0.04483573, 0.53015802, 0.14486856],
            [0.43239777, 0.55101768, 0.26464449],
            [0.32621849, 0.19570071, 0.21109308],
            [0.00427058, 0.8236585, 0.10624633],
            [0.91502668, 0.88404532, 0.54511964],
            [0.93015765, 0.36696564, 0.89621566],
            [0.82843947, 0.89936409, 0.31542809],
            [0.55872274, 0.72072949, 0.23660589],
            [0.6862211, 0.38751213, 0.72442659],
            [0.75585002, 0.3156673, 0.24465942],
            [0.18819528, 0.07084423, 0.30017963],
            [0.3114085, 0.07907702, 0.95622997],
            [0.65165037, 0.67078185, 0.9424647],
            [0.74547713, 0.94745428, 0.08235845],
            [0.12493716, 0.5104596, 0.14127418],
            [0.19623939, 0.90957077, 0.3762776],
            [0.47041158, 0.67892553, 0.55794368],
            [0.22668126, 0.99297563, 0.1639997],
            [0.52104039, 0.68769358, 0.80695813],
            [0.71800557, 0.92066772, 0.36355338],
            [0.14140174, 0.79558996, 0.93677227],
            [0.74504242, 0.95215002, 0.77158332],
            [0.18156663, 0.85247989, 0.26273548],
            [0.77190338, 0.59467077, 0.06666065],
            [0.38786498, 0.35701762, 0.56303454],
            [0.60171204, 0.56136916, 0.35953794],
            [0.86640002, 0.00790063, 0.88292733],
            [0.88294742, 0.81065809, 0.21884208],
            [0.85948352, 0.47862821, 0.07154817],
            [0.35993271, 0.77089949, 0.05107835],
            [0.08950487, 0.2583098, 0.13294603],
            [0.15018372, 0.81284571, 0.33573193],
            [0.06813842, 0.2431517, 0.42929079],
            [0.40596704, 0.44141834, 0.61716714],
            [0.28957468, 0.86902249, 0.63350422],
            [0.06226048, 0.99865183, 0.40669383],
            [0.04358824, 0.67420584, 0.09678336],
            [0.40987014, 0.52631006, 0.77173297],
            [0.7825333, 0.12394976, 0.69842977],
            [0.27463567, 0.64266637, 0.43592534],
            [0.09394694, 0.98230834, 0.26090261],
            [0.64818866, 0.583727, 0.97072491],
            [0.08335271, 0.31397212, 0.07750188],
            [0.33120111, 0.01802742, 0.78795034],
            [0.63584395, 0.63799425, 0.87479263],
            [0.43810707, 0.58713247, 0.80409746],
            [0.50648492, 0.97655942, 0.24604776],
            [0.10211654, 0.67101041, 0.91209005],
            [0.10639378, 0.4117663, 0.67404198],
            [0.40633945, 0.79838789, 0.37204934],
            [0.49471306, 0.1883239, 0.14825763],
            [0.2526727, 0.84964799, 0.8422519],
            [0.1401093, 0.6074634, 0.61225074],
            [0.8539616, 0.1907679, 0.47720403],
            [0.59184211, 0.05168494, 0.54815991],
        ]
    )


@fixture
def ndarray_10x1() -> np.ndarray:
    return np.array(
        [
            [0.71877297],
            [0.75220723],
            [0.85155436],
            [0.64818946],
            [0.3050551],
            [0.43037373],
            [0.34241431],
            [0.4821469],
            [0.05352517],
            [0.20586265],
        ]
    )


@fixture
def other_ndarray_10x1() -> np.ndarray:
    return np.array(
        [
            [0.38316237],
            [0.93698395],
            [0.87037523],
            [0.34052007],
            [0.38400216],
            [0.69561303],
            [0.39518782],
            [0.66166986],
            [0.13011383],
            [0.40386711],
        ]
    )


@fixture
def ndarray_10x1_with_nan() -> np.ndarray:
    return np.array(
        [
            [0.38316237],
            [0.93698395],
            [0.87037523],
            [0.34052007],
            [np.nan],
            [0.69561303],
            [np.nan],
            [np.nan],
            [0.13011383],
            [0.40386711],
        ]
    )


@fixture
def ndarray_100x1() -> np.ndarray:
    return np.array(
        [
            [0.30566616],
            [0.43989502],
            [0.18128658],
            [0.7755251],
            [0.47136486],
            [0.67646856],
            [0.46346319],
            [0.04670374],
            [0.06438241],
            [0.32107962],
            [0.8838221],
            [0.3139508],
            [0.5739227],
            [0.19145661],
            [0.15757423],
            [0.67197515],
            [0.59412276],
            [0.55431734],
            [0.34939693],
            [0.46040453],
            [0.06609417],
            [0.82010533],
            [0.91351814],
            [0.95594754],
            [0.08609475],
            [0.639637],
            [0.48165642],
            [0.0600109],
            [0.94334667],
            [0.53932674],
            [0.33285179],
            [0.09274535],
            [0.38814184],
            [0.75974516],
            [0.38847102],
            [0.17699909],
            [0.09941094],
            [0.38027002],
            [0.48098501],
            [0.06545218],
            [0.66040473],
            [0.01957111],
            [0.81335298],
            [0.32759791],
            [0.06474371],
            [0.05989458],
            [0.26718186],
            [0.66430456],
            [0.70274463],
            [0.65296045],
            [0.47765969],
            [0.21260151],
            [0.04661142],
            [0.59528494],
            [0.24935392],
            [0.50758155],
            [0.77340762],
            [0.94210179],
            [0.00177143],
            [0.15237597],
            [0.09572355],
            [0.60574479],
            [0.52602694],
            [0.6443574],
            [0.28074472],
            [0.24986291],
            [0.86538079],
            [0.42960728],
            [0.37052237],
            [0.69734232],
            [0.26387557],
            [0.11069894],
            [0.29218237],
            [0.24479091],
            [0.18765811],
            [0.05334685],
            [0.4858433],
            [0.25460352],
            [0.16642692],
            [0.38728472],
            [0.09978296],
            [0.92225984],
            [0.88089221],
            [0.73291154],
            [0.75856571],
            [0.2098709],
            [0.44723289],
            [0.03697343],
            [0.82175052],
            [0.71615044],
            [0.45394479],
            [0.0489991],
            [0.3215943],
            [0.49042679],
            [0.23185457],
            [0.58866208],
            [0.57025584],
            [0.01489186],
            [0.32821361],
            [0.61391918],
        ]
    )


@fixture
def array_10():
    return np.array(
        [
            0.88530871,
            0.76526098,
            0.96563537,
            0.74687934,
            0.23646222,
            0.34658094,
            0.07129607,
            0.20703913,
            0.53045704,
            0.16334841,
        ]
    )


@fixture
def arbitrary_periodic_series(long_time_index):
    freq1 = 0.0001
    freq2 = 0.00005
    amplitude1 = 1.0
    amplitude2 = 3.0

    time_in_seconds = (long_time_index - long_time_index[0]).total_seconds()

    signal1 = amplitude1 * np.sin(2 * np.pi * freq1 * time_in_seconds)
    signal2 = amplitude2 * np.sin(2 * np.pi * freq2 * time_in_seconds)

    signal = signal1 + signal2

    return pd.Series(signal, index=long_time_index, name="d")


@fixture
def features_with_nans(ndarray_10x3) -> np.ndarray:
    features_with_nans = np.where(ndarray_10x3 > 0.9, np.nan, ndarray_10x3)
    return features_with_nans


@fixture
def features_with_zeros(ndarray_10x3) -> np.ndarray:
    features_with_zeros = np.where(ndarray_10x3 < -2.0, 0, ndarray_10x3)
    return features_with_zeros


@fixture
def features_and_targets_as_array(ndarray_10x3, ndarray_10x1) -> np.ndarray:
    return np.concatenate([ndarray_10x3, ndarray_10x1], axis=1)


@fixture
def time_index():
    reference_time = pd.date_range(start="1/1/2018", periods=10, freq="D")
    return reference_time


@fixture
def long_time_index():
    reference_time = pd.date_range(start="1/1/2018", periods=100, freq="D")
    return reference_time


@fixture
def arbitrary_unnamed_pd_series(array_10, time_index):
    return pd.Series(array_10, index=time_index)


@fixture
def arbitrary_named_pd_series(array_10, time_index):
    return pd.Series(array_10, index=time_index, name="d")


@fixture
def simple_feature_names():
    return ["a", "b", "c"]


@fixture
def wildcard_feature_names():
    return ["a_1", "a_2", "b_1"]


@fixture
def other_feature_names():
    return ["e", "f"]


@fixture
def simple_target_names():
    return ["z"]


@fixture
def other_target_names():
    return ["x"]


@fixture
def simple_df(ndarray_10x3, time_index, simple_feature_names):
    return pd.DataFrame(ndarray_10x3, index=time_index, columns=simple_feature_names)


@fixture
def nan_simple_df(ndarray_10x3_with_nan, time_index, simple_feature_names):
    return pd.DataFrame(
        ndarray_10x3_with_nan, index=time_index, columns=simple_feature_names
    )


@fixture
def wildcard_df(ndarray_10x3, time_index, wildcard_feature_names):
    return pd.DataFrame(ndarray_10x3, index=time_index, columns=wildcard_feature_names)


@fixture
def other_df(ndarray_10x2, time_index, other_feature_names):
    return pd.DataFrame(ndarray_10x2, index=time_index, columns=other_feature_names)


@fixture
def df_with_nans(features_with_nans, time_index, simple_feature_names):
    return pd.DataFrame(
        features_with_nans, index=time_index, columns=simple_feature_names
    )


@fixture
def df_with_zeros(features_with_zeros, time_index, simple_feature_names):
    return pd.DataFrame(
        features_with_zeros, index=time_index, columns=simple_feature_names
    )


@fixture
def long_df(ndarray_100x3, long_time_index, simple_feature_names):
    return pd.DataFrame(
        ndarray_100x3, index=long_time_index, columns=simple_feature_names
    )


@fixture
def single_column_df(ndarray_10x1, time_index, simple_target_names):
    return pd.DataFrame(ndarray_10x1, index=time_index, columns=simple_target_names)


@fixture
def nan_single_column_df(ndarray_10x1_with_nan, time_index, simple_target_names):
    return pd.DataFrame(
        ndarray_10x1_with_nan, index=time_index, columns=simple_target_names
    )


@fixture
def other_single_col_df(other_ndarray_10x1, time_index, other_target_names):
    return pd.DataFrame(
        other_ndarray_10x1, index=time_index, columns=other_target_names
    )


@fixture
def long_single_col_df(ndarray_100x1, long_time_index, simple_target_names):
    return pd.DataFrame(
        ndarray_100x1, index=long_time_index, columns=simple_target_names
    )


@fixture
def dataarray_10x3(ndarray_10x3, simple_feature_names, time_index):
    return xr.DataArray(
        ndarray_10x3,
        coords={"time": time_index, "variable": simple_feature_names},
        dims=["time", "variable"],
        attrs={"_vartype": "feature"},
    )


@fixture
def dataarray_10x1(ndarray_10x1, simple_target_names, time_index):
    return xr.DataArray(
        ndarray_10x1,
        coords={"time": time_index, "variable": simple_target_names},
        dims=["time", "variable"],
        attrs={"_vartype": "target"},
    )


@fixture
def dataset_10x3(dataarray_10x3):
    return dataarray_10x3.to_dataset("variable")


@fixture
def dataset_10x1(dataarray_10x1):
    return dataarray_10x1.to_dataset("variable")


@fixture
def simple_attributes():
    return {"a": {"k_test": "value_1"}, "b": {"k_test": "value_2"}}


@fixture
def wildcard_attributes_features():
    return {"a*": {"k_test": "value_1"}}


@fixture
def wildcard_attributes_targets():
    return {"*": {"k_test": "value_2"}}


@fixture
def simple_timeseries(simple_df, single_column_df):
    return Timeseries(features=simple_df, targets=single_column_df)


@fixture
def simple_timeseries_with_nan(nan_simple_df, nan_single_column_df):
    return Timeseries(features=nan_simple_df, targets=nan_single_column_df)


@fixture
def wildcard_timeseries(wildcard_df, single_column_df):
    return Timeseries(features=wildcard_df, targets=single_column_df)


@fixture
def simple_timeseries_with_attrs(simple_df, single_column_df, simple_attributes):
    return Timeseries(
        features=simple_df, targets=single_column_df, attrs=simple_attributes
    )


@fixture
def simple_timeseries_with_units(timeseries_of_integers):
    ts = timeseries_of_integers.copy()
    ts.set_attrs_by_item(
        {"a": {"units": "u"}, "b": {"units": "u"}, "c": {"units": "u"}}
    )
    return ts


@fixture
def simple_timeseries_with_nans(df_with_nans, single_column_df, simple_attributes):
    return Timeseries(
        features=df_with_nans,
        targets=single_column_df,
        attrs=simple_attributes,
    )


@fixture
def simple_timeseries_with_zeros(df_with_zeros, single_column_df, simple_attributes):
    return Timeseries(
        features=df_with_zeros,
        targets=single_column_df,
        attrs=simple_attributes,
    )


@fixture
def long_timeseries(long_df, long_single_col_df, simple_attributes):
    return Timeseries(
        features=long_df,
        targets=long_single_col_df,
        attrs=simple_attributes,
    )


@fixture
def timeseries_of_integers():
    df = pd.DataFrame(
        {"a": [1, 2, 5, 1, 1, 3], "b": [3, 1, 2, 1, 5, 1], "c": [7, 5, 2, 1, 3, 1]},
        index=pd.date_range("01/01/2001", periods=6, freq="h"),
    )
    return Timeseries.from_dataframe(df, target_names="b")


@fixture
def timeseries_of_integers_with_zeros():
    df = pd.DataFrame(
        {
            "a": [1, 2, 5, 1, 1, 3],
            "b": [3, 1, 0, 1, 5, 1],
            "c": [0, 0, 2, 1, 3, 1],
        },
        index=pd.date_range("01/01/2001", periods=6, freq="h"),
    )
    return Timeseries.from_dataframe(df, target_names="b")


@fixture
def empty_ds():
    return xr.Dataset(coords={"time": ("time", pd.to_datetime([]))})


@fixture
def simple_dataset(simple_df, single_column_df):
    df = pd.concat([simple_df, single_column_df], axis=1)
    df.index.name = "time"
    return xr.Dataset.from_dataframe(df)


@fixture
def other_dataset_with_attrs(other_df):
    other_df.index.name = "time"
    ds = xr.Dataset.from_dataframe(other_df)
    ds["e"].attrs = {"var_attr": "attr_value"}
    return ds


@fixture
def dataset_without_time(simple_df, single_column_df):
    df = pd.concat([simple_df, single_column_df], axis=1)
    return xr.Dataset.from_dataframe(df)
