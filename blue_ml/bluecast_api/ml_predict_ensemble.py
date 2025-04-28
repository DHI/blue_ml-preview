#!/usr/bin/env python3
#

"""
Run a pre-trained Machine Learning model given a set of input vectors (files, dfs0)
and write prediction output vectors to a separate set of files (dfs0).
"""

import argparse
import json
import os.path
import sys

import mikeio
import numpy as np
import pandas as pd

from blue_ml import CONFIG, BluePipeline, Timeseries, machinelearning, transforms

CONFIG.strict_source_seperator = False

## TODO/NEXT:
# * Define a simple set of file-scoped variables for config, features, predictions.
#    Also, for eg hard-coded (tuples) for eg allowed config parameter values and such.
# * Parse and test the config once, update global vars
# * Add debug options (to "model" part of config) consisting of:
#    a. A "debug" (or "enable_debug") boolean (default false)
#    b. A "debug_options" adding *optional* elements:
#        - save_features (filename) - save features to file, npy, for later reference.
#        - save_predictions (filename) - save predictions to file, npy, for later reference.
#        - check_features (filename) - read file (npy) - compare with features.
#        - check_predictions (filename) - read file (npy) - compare with predictions.
#        - check_accuracy, float, eg 1e-6 to use for check_features and check_predictions.


########################################
#
# SANITY CHECK ON PYTHON VERSION
#
########################################
# We use some features (eg dict rather than typing.Dict) from modern python.
# Some are defined in 3.9.x, so let's require at least 3.10.0
# NOTE: This will normally be executed before any of the code is read/compiled
# and before most of the libs have been loaded (import statements)
#   Minimum required version as a tuple
required_version = (3, 10, 0)
required_version_str = ".".join(map(str, required_version))
#   Current Python version as a tuple
current_version = sys.version_info
current_version_str = (
    f"{current_version.major}.{current_version.minor}.{current_version.micro}"
)
#
# Check if the current Python version is at least the required version
if current_version < required_version:
    errmsg = f"Python version is {current_version_str}. Upgrade to at least Python {required_version_str}"
    print(errmsg)
    sys.exit(errmsg)


########################################
#
# METHODS / ROUTINES / SUBS
#
########################################


# ---------------------------------------
# DEFINE COMMAND LINE OPTIONS, FLAGS, AND ARGUMENTS
# ---------------------------------------
def define_commandline_parser() -> argparse.ArgumentParser:
    """
    Defines and returns an argument parser for the script, specifying command line options,
    flags, and arguments for running a pretrained ML model.
    """

    cmd_description = """Run a pretrained Machine Learning (ML) model.
        Input and output must be Mike dfs0 files with one time series per file.
        Configuration of the actual ML model type and parameters as well as inputs and outputs
        is done through a JSON config file"""

    parser = argparse.ArgumentParser(description=cmd_description)

    ## MANDATORY ARGUMENTS
    # *none*

    ### OPTIONAL ARGUMENTS:

    # For build/install stuff:
    #  NOTE: This flag is not actually used by parser, but will be snatched before
    #   the parser gets to the arguments. The present add_argument is just to make
    #   sure that the correct help text etc is displayed
    parser.add_argument(
        "--testprereqs",
        dest="testprereqs",
        action="store_true",
        default=False,
        help="flag to just test prerequisistes (use statements) no actual run",
    )

    ### POSITIONAL ARGUMENTS

    ## Config file. This is a mandatory argument, and we *could* use a positional argument for it?
    parser.add_argument(
        "configfile",
        action="store",
        metavar="<CONFIG.JSON>",
        help="Config file for the ML-model to run.",
    )
    # TODO: Need to add a description of the file

    return parser


# ---------------------------------------
# Parse command line
# ---------------------------------------
def parse_commandline(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse the command line arguments, deal with any de-normal stuff,
    and return the standard argparse Namespace with read arguments.

    Parameters
    ----------
    parser (argparse.ArgumentParser): The command line parser, which is set
        up with help text and argument definitions for this program.

    """
    # Sanity check to be able to do a test of prerequisites (import lines) with a single argument.
    # Run script with --testprereqs and if imports are OK, then it will exit with code zero (aka "OK")
    # We want to do this before argparser actually parses the line, as argparser might complain
    # about missing positional arguments.
    # Thus, we simply scan the command line for the right argument (double-dashes and all included).
    for myarg in sys.argv[1:]:
        if myarg == "--testprereqs":
            print("Prerequisistes apparently OK.")
            exit(0)
    #
    # Actually parse arguments.
    # This will complain if there are missing (or too many) positional arguments.
    # This makes --testprereqs not work... Thus the previous test.
    args = parser.parse_args()

    return args


# ---------------------------------------
# Read and parse config file
# ---------------------------------------
def read_config(configfile: str) -> dict:
    """Reads a JSON configuration file and returns the parsed dictionary.

    Parameters
    ----------
        configfile (str): The path to the configuration file, which must be in JSON format

    Returns
    ----------
        dict: A dictionary with the parsed JSON data (if successful).

    Raises
    ----------
        Exception: If there are any issues reading or parsing the file.
    """
    # Use a single-iteration loop for unified error handling at the end.
    errmsg = ""
    json_as_string = None  # Initialize to None to detect unassigned issues later
    config_data = None  # Same for config_data

    for _ in range(1):  # Explicit single iteration
        # Argument sanity checks:
        if not configfile:
            errmsg = (
                "Need a not-empty value for configfile argument. Got '%s'" % configfile
            )
            break

        configfile = str(configfile)
        print(f"Reading config file {configfile}")

        if not os.path.exists(configfile):
            errmsg = f"Cannot read config {configfile} - file does not seem to exist"
            break

        try:
            with open(configfile, "r") as file:
                json_as_string = file.read()  # Read the file into a string
        except IOError as e:
            errmsg = f"Failed to read file: {str(e)}"
            break
        except (
            Exception
        ) as e:  # Catch-all for any other unexpected exceptions during file reading
            errmsg = f"Unexpected error reading file: {str(e)}"
            break

        if json_as_string is None:
            errmsg = "Somehow reading config file failed: json_as_string was not correctly read (is None)"
            break

        if not isinstance(json_as_string, str):
            errmsg = "Data read from file (json_as_string) is not a string"
            break

        print("Parsing content from read config file")
        try:
            config_data = json.loads(
                json_as_string
            )  # Parse the string into a Python dictionary
        except json.JSONDecodeError as e:
            errmsg = f"Failed to parse JSON: {str(e)}"
            break
        except (
            Exception
        ) as e:  # Catch-all for any other unexpected exceptions during JSON parsing
            errmsg = f"Unexpected error parsing JSON: {str(e)}"
            break

        if config_data is None:
            errmsg = "Somehow parsing config file data failed: config_data was not correctly read (is None)"
            break

        if not isinstance(config_data, dict):
            errmsg = "Parsed config file data failed: Result is not a dictionary"
            break

        # We should only get here, if there are no errors:
        print(f"Config file ({configfile}) successfully read and parsed")

    # Deal with errors in a unified way:
    if errmsg:
        print(f"Error: {errmsg}")
        raise Exception(errmsg)

    return config_data


def validate_config(config_data: dict) -> None:
    """Check that the config contains the right elements, and maybe even that each element looks "appropriate"

    Parameters
    ----------
    config_data : dict
        An internal (dict) representation of the (json) config file.

    Raises
    ------
    AssertionError
        If there are any elements (keys) missing from the config, or if some elements seem somehow wrong, then
        an exception is thrown.
    """
    required_keys = ["input", "output", "model"]
    for key in required_keys:
        if key not in config_data:
            errmsg = f"Missing required JSON element '{key}' in config file"
            print(errmsg)
            raise AssertionError(errmsg)

    model_config = config_data["model"]
    required_keys = ["id", "imin", "imax", "filename"]
    for key in required_keys:
        if key not in model_config:
            errmsg = f"Missing required JSON element '{key}' in model config"
            print(errmsg)
            raise AssertionError(errmsg)

    # if "$schema" in config_data:
    #    # TODO Fetch schema and test with eg jsonschema.validate
    return


def read_apply_save(config_data):
    # Shorthand to model part:
    model_config = config_data["model"]

    is_ensemble = False
    if "ensemble" in model_config:
        is_ensemble = model_config["ensemble"]

    if is_ensemble:
        ensemble_properties = model_config["ensemble_properties"]

        n_ensembles = len(ensemble_properties)

        for k, v in ensemble_properties.items():
            ENSEMBLE_MEMBER = v
            timeseries, prediction_times = read_input(
                config_data, ENSEMBLE_MEMBER=ENSEMBLE_MEMBER
            )
            prediction_data = apply_ml_model(
                config_data=config_data, feature_data=timeseries
            )  # feature_data.T results in failure, so no auto-transpose!

            # Save file with prediction
            save_prediction_file(
                config_data=config_data,
                prediction_data=prediction_data,
                prediction_times=prediction_times,
                ENSEMBLE_MEMBER=ENSEMBLE_MEMBER,
            )

        return None

    else:
        timeseries, prediction_times = read_input(config_data, ENSEMBLE_MEMBER=None)
        prediction_data = apply_ml_model(
            config_data=config_data, feature_data=timeseries
        )  # feature_data.T results in failure, so no auto-transpose!

        # Save file with prediction
        save_prediction_file(
            config_data=config_data,
            prediction_data=prediction_data,
            prediction_times=prediction_times,
            ENSEMBLE_MEMBER=None,
        )


def read_input(config_data: dict, ENSEMBLE_MEMBER=None) -> tuple[np.ndarray, pd.Index]:
    """Parse input-related configuration parts, read time series data from files,
    creating input features for the ML model.
    "Time zero" (i=0) is defined as the time-of-last-measurement (after temporal resampling).
    Measurements will be used from imin to i=0, while forecast/model metrics are used from imin to imax (both inclusive).

    Parameters
    ----------
    config_data : dict
        JSON config data in Dict form, see schema.

    Returns
    -------
    np.ndarray
        1D vector of input features.
        The vector is assembled one metric (feature) at a time starting with each measurement
        (1-imin data values of each), followed by model values in the order given in the config.
        For model metrics, there will be 1+imax-imin data values per metric.

    Raises
    ------
    Exception
        Exceptions may be raised on config errors, missing files, non-conforming files etc.
    """
    # Initialise Timeseries
    ts = Timeseries()
    # This will be a list of the actual features to use in the ML model.
    # The list will be ordered, and time series for all features will be appended to a single long input vector.
    use_features = []
    feature_dataframes = {}  # noqa: F841
    # Read features (input time series) may be scaled by other features and/or constant factors.
    # Initially, we just store the info in lists of dicts feature => scaleby,
    # and the actual scaling is then done in a second loop
    use_scale_by_feature = []  # noqa: F841
    use_scale_by_factor = []  # noqa: F841
    # We will also (for quick reference) assemble a dict of the actual read features, which can be used for scaling:
    available_scaling_features = {}
    # Measurements are "special" in the sense that they are "not forecasts".
    # The "latest measurement time" will set the basis for the entire ML forecast
    input_is_measurement = True  # Presently just the first input!
    latest_observation_time = None
    # This will be required start/stop for input (except for measurements/first file)
    time_start = None
    time_end = None
    # errmsg is set in the loop for unified error control
    # First loop is for parsing metadata *and* reading the individual item timeseries into dataseries
    errmsg = ""
    for _ in [1]:
        # Shorthand to model part:
        model_config = config_data["model"]

        try:
            imin = int(model_config["imin"])
            imax = int(model_config["imax"])
        except Exception as e:
            errmsg = f"Failed to convert model index {model_config['imin']}:{model_config['imax']} to integer: {e}"
            break
        # Sanity checks on the indices:
        if imin > 0:
            errmsg = f"Config error: Cannot use imin>0, as i=0 corresponds to latest observation. Got imin={imin}"
            break
        if imax < 0:
            errmsg = f"Config error: Cannot use imax<0, as that means that there is no foreacst. Got imax={imax}"
            break

        for inputcfg in config_data["input"]:
            ds = None
            if "id" not in inputcfg:
                errmsg = (
                    f"CONFIG ERROR: Got input element without 'id' element: {inputcfg}"
                )
                break
            if "dfs0" not in inputcfg:
                errmsg = f"CONFIG ERROR: Got input element without 'dfs0' element: {inputcfg}"
                break
            id = inputcfg["id"]  # ID will also be the feature-name
            dfs0 = inputcfg["dfs0"]
            if "filename" not in dfs0:
                errmsg = f"CONFIG ERROR: Got input-dfs0 without 'filename' element: {inputcfg}"
                break
            filename = dfs0["filename"]

            if ENSEMBLE_MEMBER:
                filename = filename.format(ENSEMBLE_MEMBER=ENSEMBLE_MEMBER)

            # cwd = os. getcwd();
            # filename = os.path.join(os.getcwd(), filename);

            print(f"Reading input {id} from file {filename}")
            if not os.path.isfile(filename):
                errmsg = f"No such file: {filename}"
                break

            try:
                if "itemname" in dfs0:
                    itemname = dfs0["itemname"]
                    print(f" explicitly reading item={itemname}")
                    ds = mikeio.read(filename, items=itemname)  #
                else:
                    ds = mikeio.read(filename)
            except Exception as e:
                errmsg = f"Failed to parse file with MikeIO: {filename}: {e}"
                break
            # Sanity check:
            if len(ds) > 1:  # Checking that timeseries contain one item
                errmsg = "Time series must only contain one item"
                break
            # Convert dataseries to single-series dataframe
            fdataframe = ds.to_dataframe()
            # Rename primary (only at this point) column to use ID/feature name
            # This overwrites any item naming from file so we can easier reference it
            fdataframe.rename(columns={fdataframe.columns[0]: id}, inplace=True)
            # This is for adding to scaleby or usefeatures.
            # The point is, that if directional, then it will be overwritten to two new featurenames
            these_features = [id]
            # Get rid of rows with missing values before any later resampling
            fdataframe = fdataframe.dropna()

            # Mark these features to be available for scaling.
            # Note that a directional feature should NOT be used for scaling in its raw form,
            for feat in these_features:
                available_scaling_features[feat] = True

            if "useFeature" in inputcfg and not inputcfg["useFeature"]:
                # This is the special case, where we do *not* use the feature!
                # (The if-test could be negated, but that wpuld be even harder to read)
                pass
            else:
                # Use this/these features
                print(f"Will use as {these_features} feature(s)")
                use_features.extend(these_features)

            # Resample the cleaned dataframe to hourly data: NOTE/TODO: This might be something to look at in the future!
            try:
                fdataframe = fdataframe.resample("h").nearest()
            except Exception as e:
                errmsg = f"Failed to resample dataframe for feature {id}: {e}"
                break
            #
            # For observation (first feature) we need to find "latest observation time" (in hours),
            # which will be the bases for all other indexing later.
            if "isMeasurement" in inputcfg and inputcfg["isMeasurement"]:
                try:
                    input_is_measurement = True
                except Exception as e:
                    errmsg = f"Failed to convert isMeasurement='{inputcfg['isMeasurement']}' to bool in {inputcfg}: {e}"
                    break
            else:
                input_is_measurement = False
                # Setting attribute, will be required later.
                inputcfg["isMeasurement"] = False

            if input_is_measurement:
                mytime = fdataframe.index[-1]
                if latest_observation_time is None or mytime < latest_observation_time:
                    latest_observation_time = mytime
                    print(f"Updating latest observation time to {mytime}")
                    # As we have observation time, we will use the imin, imax to set a necessary time range for later (non-measurement) data
                    # min_time = latest_observation_time + DateTime.TimeDelta
                    time_start = latest_observation_time + pd.DateOffset(hours=imin)
                    time_end = latest_observation_time + pd.DateOffset(hours=imax)
                    print(
                        f"Updating required time range for input to '{time_start}' to '{time_end}'"
                    )
            else:
                print(f"Data covers {fdataframe.index[0]} to {fdataframe.index[-1]}")
                # print(f"DEBUG1: {fdataframe.index[0]} > {time_start}")
                if time_start is not None and fdataframe.index[0] > time_start:
                    errmsg = f"Input data starts after required start time ({fdataframe.index[0]} vs {time_start})"
                    break
                # print(f"DEBUG2: {fdataframe.index[-1]} < {time_end}")
                if time_end is not None and fdataframe.index[-1] < time_end:
                    errmsg = f"Input data ends before required end time ({fdataframe.index[-1]} vs {time_end})"
                    break

            # Store in a Timeseries
            item_attrs = {}
            if "attrs" in inputcfg:
                item_attrs = inputcfg["attrs"]

            ts.add_features(fdataframe, attrs={id: item_attrs})

        # Bail out of unifying loop if error is detected:
        if errmsg:
            break

        if latest_observation_time is None:
            latest_observation_time = ts.time[0]

        # Finding start index - this is the index in the dataframe, which corresponds to the time of the last observation
        index_zero = None
        for i in range(len(ts.time)):
            if ts.time[i] == latest_observation_time:
                index_zero = i
                break
        if index_zero is None:
            errmsg = f"Failed to find latest observation time ({latest_observation_time}) in feature dataframe"
            break

        # obsfeaturename = use_features[0]
        # last_obs_value = ts.to_dataframe(multiindex=False)[obsfeaturename][index_zero]
        # print(
        #     f"Latest observation of {obsfeaturename}[t={latest_observation_time}] = {last_obs_value}"
        # )

        index_first = index_zero + imin
        index_last = index_zero + imax

        if index_first < 0:
            errmsg = f"Not enough data prior to latest observation. imin={imin}, but index_zero={index_zero}. This makes the first index to use negative (index_first={index_first})"
            break
        if index_last > len(ts.time) - 1:
            errmsg = f"Not enough forecast data to have imax={imax} steps after latest observation ({latest_observation_time}). Forecast data ends at {ts.time[-1]}"
            break
        # Optional elements:
        if "ipredmin" in model_config:
            ipredmin = int(model_config["ipredmin"])
        else:
            ipredmin = 0
        if "ipredmax" in model_config:
            ipredmax = int(model_config["ipredmax"])
        else:
            ipredmin = imax

        # Extract prediction times from DataFrame based on set prediction min/max index:
        target_times = ts.time[
            index_zero + ipredmin : index_zero + ipredmax + 1
        ]  # test -72:0 vs 0:72

        # Extract the features from the timeseries
        ts = ts.isel(time=slice(index_zero, index_zero + ipredmax + 1))

        # Apply feature transforms (if any) to the timeseries
        if "filenamePipeline" in model_config:
            filenamePipeline = model_config["filenamePipeline"]
            print(f"Reading pipeline from file {filenamePipeline}")
            pipe = BluePipeline.read(filenamePipeline)
            print(f"Transforming data from {filenamePipeline}")
            try:
                ts = pipe.transform(ts)
            except Exception as e:
                errmsg = f"Failed to apply pipeline from {filenamePipeline}: {e}"
                break

        # Apply feature transforms (if any) to the timeseries
        if "filenameScalerFeatures" in model_config:
            filenameScaler = model_config["filenameScalerFeatures"]
            print(f"Reading scaler from file {filenameScaler}")
            scaler = transforms.read(filenameScaler)
            print(f"Transforming data from {filenameScaler}")
            ts = scaler.transform(ts)

        # Quality control: check that names match that of the original model
        if "filenameAssertNames" in model_config:
            fn_assert = model_config["filenameAssertNames"]
            print(f"Checking feature names and ordering from {fn_assert}")
            try:
                assert_Names = transforms.read(fn_assert)
                _ = assert_Names.transform(ts)
            except Exception:
                errmsg = f"Failed to assert names in timeseries from {fn_assert}"
                break

    # Deal with errors in a unified way:
    if errmsg:
        print(f"Error: {errmsg}")
        raise Exception(errmsg)

    return ts, target_times


########################################
#
#  DEFINE, READ and APPLY MODELS
#
########################################
def apply_ml_model(config_data: dict, feature_data: np.ndarray) -> np.ndarray:
    errmsg = ""
    for _ in [1]:
        # Sanity check on input data: must have a 1-D array
        if len(feature_data.shape) == 1:
            # Reshape to column vector:
            print("Reshaping features (is vector) to explicit 2D row vector")
            feature_data = feature_data.reshape(1, -1)
        print(f"Feature shape={feature_data.shape}")
        if len(feature_data.shape) == 2 and feature_data.shape[0] == 1:
            # This is the normal
            pass
        else:
            # TODO: Fix dum-test of feature vector size!
            pass
            # errmsg=f"Expected 1D column-vector feature data, ie shape=(1,N), but got features with shape={feature_data.shape}."
            # break

        if "model" not in config_data:
            errmsg = "Missing 'model' part of config: {config_data}"
            break
        model_config = config_data["model"]

        for mkey in ["filename"]:  # "type" removed
            if mkey not in model_config:
                errmsg = "Missing '{mkey}' in model-section of : {model_config}"
                break

        # ml_type = model_config["type"]
        ml_file = model_config["filename"]

        # Sanity check
        if not os.path.isfile(ml_file):
            errmsg = f"No such file: {ml_file}, named as 'filename' in model config section: {model_config}"
            break

        ML = None
        try:
            print("Reading Blue_ML model")
            ML = machinelearning.read(ml_file)
            # Note: Doing the predict right away seems to give better error-handling
            # likely due to the scope of sklearn and xgboost
            print(f"Executing ML-predict using {ml_file}")
            predict_data = ML.predict(feature_data).targets

        except Exception as e:
            errmsg = f"Failed to load or predict model from file {ml_file}: {e}"
            break

        # Ivnerse scaling
        # Apply feature transforms (if any) to the timeseries
        if "filenameScalerTargets" in model_config:
            filenameScaler = model_config["filenameScalerTargets"]
            print(f"Reading scaler from file {filenameScaler}")
            scaler = transforms.read(filenameScaler)
            print(f"Inverse Transforming data from {filenameScaler}")
            predict_data = scaler.inverse_transform(predict_data)

        # For now, we throw away all of the meta data.
        item_name = config_data["output"][0]["dfs0"]["itemname"]
        predict_data = transforms.DeLagTargets(target_base_name=item_name).transform(
            predict_data
        )
        # From this step, eveything is as before
        predict_data = predict_data.values.T

        print(
            f"Raw predictions is type={type(predict_data)} shape={predict_data.shape}"
        )

        if len(predict_data.shape) > 2 or len(predict_data.shape) < 1:
            errmsg = f"Expected predictions to be 1D or 2D, but got shape={predict_data.shape}"
            break

        # Possibly somehow change the way the predictions are interpreted
        predictionsOrdering = None
        if "predictionsOrdering" in model_config:
            predictionsOrdering = model_config["predictionsOrdering"]

        # What to do with default?
        if predictionsOrdering is None:
            if len(predict_data.shape) == 1:
                # Reshape 1D vector to a 2D explicit row-vector
                print("Defaulting reshape of vector prediction to 2D row-vector")
                predictionsOrdering = "concatenate"
            else:
                # Len==2
                if predict_data.shape[0] == 1:
                    # Is a column vector, so dont touch
                    print("Defaulting no reshape of 2D row-vector prediction")
                    predictionsOrdering = "none"
                elif predict_data.shape[1] == 1:
                    # Reshape 2D row-vector to 2D column-vector
                    print(
                        "Defaulting reshape of 2D column-vector prediction to 2D row-vector"
                    )
                    predictionsOrdering = "concatenate"
                else:
                    # Dont really know what to do here. Assume that "none" is OK?
                    print("Defaulting no reshape of 2D array prediction")
                    predictionsOrdering = "none"

        if predictionsOrdering == "none":
            # Hard-config for "do nothing", as "nothing" is not the default
            pass
        elif predictionsOrdering == "transpose":
            print("Transposing prediction array")
            predict_data = predict_data.T
        elif predictionsOrdering == "concatenate":
            # Reorder to single column-vector
            print("Reshaping prediction array to explicit-row vector")
            predict_data = predict_data.reshape(
                [
                    1,
                    -1,
                ]
            )
        else:
            errmsg = f"Unexpected reshape type of predictions: predictionsOrdering={predictionsOrdering}"
            break

        print(
            f"Final predictions is type={type(predict_data)} shape={predict_data.shape}"
        )

    # Deal with errors in a unified way:
    if errmsg:
        print(f"Error: {errmsg}")
        raise Exception(errmsg)

    return predict_data  # Really return the TARGET data


def save_prediction_file(
    config_data: dict,
    prediction_data: np.ndarray,
    prediction_times: np.ndarray,
    ENSEMBLE_MEMBER=None,
) -> None:
    """Save ML prediction vector as dfs0 file.

    Parameters
    ----------
    config_data : dict
        Parsed YAML config as a dict (TODO: Change to use file-scoped variables)
    prediction_data : np.ndarray
        Prediction vector from ML.predict
    prediction_data : np.ndarray
        Vector with time values for time series - same shape as prediction_data
    """

    if "output" not in config_data:
        errmsg = "Missing entire output section in config"
        print(errmsg)
        raise (errmsg)
    if len(config_data["output"]) == 0:
        errmsg = "Entire output section in config seems empty (no elements)"
        print(errmsg)
        raise (errmsg)

    noutputs = len(config_data["output"])
    # It is assumed that the outputs are columns of the prediction_data
    # So let's add a few sanity checks here:
    if len(prediction_data.shape) != 2:
        errmsg = f"Expected 2D predictions, but got shape={prediction_data.shape}"
        print(errmsg)
        raise (errmsg)

    if prediction_data.shape[1] != prediction_times.size:
        errmsg = f"Expected first prediction-dimension to be time, but ntimes={prediction_times.size} and len(dim[1])={prediction_data.shape[1]}"
        print(errmsg)
        raise (errmsg)

    if prediction_data.shape[0] != noutputs:
        errmsg = f"Expected second prediction-dimension to be outouts, but noutputs={noutputs} and len(dim[0])={prediction_data.shape[0]}"
        print(errmsg)
        raise (errmsg)

    print(
        f"Will save {noutputs} file(s) with {prediction_times.size} timesteps in each"
    )

    for ioutput in range(noutputs):
        print(f"Processing output {ioutput + 1} of {noutputs}")

        outputconf = config_data["output"][ioutput]  # TODO: Loop over outputs?
        if "id" not in outputconf:
            errmsg = "Config error: Missing id-element in output"
            print(errmsg)
            raise (errmsg)
        id = outputconf["id"]

        if "dfs0" not in outputconf:
            errmsg = "Config error: Missing dfs0-element in output"
            print(errmsg)
            raise (errmsg)
        dfs0conf = outputconf["dfs0"]

        if "filename" not in dfs0conf:
            errmsg = "Config error: Missing filename-element in output dfs0"
            print(errmsg)
            raise (errmsg)

        outputfile = dfs0conf["filename"]
        if ENSEMBLE_MEMBER:
            outputfile = outputfile.format(ENSEMBLE_MEMBER=ENSEMBLE_MEMBER)

        itemname = id
        if "itemname" in dfs0conf:
            itemname = dfs0conf["itemname"]

        eumtype = mikeio.EUMType.Undefined
        eumunit = mikeio.EUMUnit.undefined
        # Look for hardcoded well-known types:
        if "itemtype" in dfs0conf:
            itemtype = dfs0conf["itemtype"]
            print(f"Setting dfs-file EumType and EumUnit for itemtype={itemtype}")
            if itemtype == "Hm0":
                eumtype = mikeio.EUMType.Significant_wave_height
                eumunit = mikeio.EUMUnit.meter
            else:
                errmsg = f"ERROR: No such hard-coded default itemtype: '{itemtype}'"
                print(errmsg)
                raise Exception(errmsg)
        # Alternative: Look for explicit type and unit:
        else:
            if "pyeumtype" in dfs0conf and "pyeumunit" in dfs0conf:
                typestring = dfs0conf["pyeumtype"]
                unitstring = dfs0conf["pyeumunit"]
                print(f"Setting dfs EumType={typestring}")
                try:
                    eumtype = eval("mikeio.EUMType." + typestring)
                except Exception as ex:
                    print(f"Failed to convert '{typestring}' into EumType: {ex}")
                    raise
                print(f"Setting dfs EumUnit={unitstring}")
                try:
                    eumunit = eval("mikeio.EUMUnit." + unitstring)
                except Exception as ex:
                    print(f"Failed to convert '{typestring}' into EumUnit: {ex}")
                    raise
            elif "eumtype" in dfs0conf or "eumunit" in dfs0conf:
                errmsg = "ERROR: Output dfs0 eumtype and eumunits must be given both or not at all"
                print(errmsg)
                raise (errmsg)

        print(f"Saving file {outputfile}")
        item = mikeio.ItemInfo(name=itemname, itemtype=eumtype, unit=eumunit)
        da = mikeio.DataArray(
            data=prediction_data[ioutput, :], time=prediction_times, item=item
        )
        try:
            da.to_dfs(outputfile)
        except Exception as ex:
            print(f"Failed to store predictions in file: {ex}")
            raise


########################################
#
#  ACTUAL PROGRAM IS HERE
#  BUT: It should be called/executed only if __name__ == "__main__" (see below)
#
########################################
def main():
    """
    Actual program to run if script is executed from command line
    """
    # Get a parser to process the command line
    parser = define_commandline_parser()
    # Actually process the command line
    args = parse_commandline(parser=parser)

    # Read and parse the config file
    config_data = read_config(configfile=args.configfile)

    # Sanity check on config file.
    # TODO: Actually convert config into global variable settings?
    validate_config(config_data=config_data)

    # Get the input(s) and construct a unified feature vector for input to the ML:
    feature_data, prediction_times = read_input(config_data)
    # feature_data = np.append(feature_data, 42) # FAKE DATA TO SEE IF ML FAILS
    print(f"Read input data into an array of shape: {feature_data.shape}")

    ## THIS IS ALL DEBUG STUFF:
    if False:
        print("Loading test featureset")
        f2 = np.load(r"testdata_exits\\Features_array.npy")
        print("f2", f2.shape)
        # if (len(f2.shape)>1):
        #   f2 = f2.reshape([-1,])
        # print("f2r",f2.shape)
        print(f"fi[0]: {feature_data[0, :]}")
        print(f"f2[0]: {f2[0, :]}")
        print(f"FEAT Max-diff: {np.max(np.abs(f2 - feature_data))}")
        print(f2 - feature_data)
        aa = np.where(np.abs(f2 - feature_data) > 1e-1)[0]
        print("aa", type(aa), len(aa))
        if aa.size > 0:
            print("Feature diffs:")
            print(" idx  JMAT    BJB")
            for i in range(aa.size):
                idx = aa[i]
                print(idx, f2[idx], feature_data[idx])

    # Read and apply the ML model using the constructed feature data:
    prediction_data = apply_ml_model(
        config_data=config_data, feature_data=feature_data
    )  # feature_data.T results in failure, so no auto-transpose!

    ## THIS IS ALL DEBUG STUFF:
    if False:
        p2 = np.load(r"testdata_exits\\Output_array.npy")
        print(f"PRED Max-diff: {np.max(np.abs(p2 - prediction_data))}")

    # Save file with prediction
    save_prediction_file(
        config_data=config_data,
        prediction_data=prediction_data,
        prediction_times=prediction_times,
    )

    print("All done")


## Last is first: Processing starts here after all methods have been defined:
if __name__ == "__main__":
    main()
    exit(0)
