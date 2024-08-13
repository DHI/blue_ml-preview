from blue_ml import Timeseries, ItemType
import mikeio
import matplotlib.pyplot as plt
import os

os.chdir("d:\\STKI\\cloned_repos\\blue_ml\\notebooks\\Dev")

# Global wave model
folderpath = r"..\..\tests\testdata\uk_waves"
fn = rf"{folderpath}\P2_ERA5v2_Global_SW_ERA5_v2_-3.289952_53.539303_13.5_26170.2_1979-01-01_2023-12-31_.dfs0"
data_features = mikeio.read(fn, time=slice("2000", "2005"))

# Downscaled wave model - our prediction aim
fn = rf"{folderpath}\P1_NEur_North_Europe_SW_CFSR_-3.270193_53.539253_13.7_2589.8_1979-01-01_2024-04-01_.dfs0"
data_labels = mikeio.read(fn, time=slice("2001", "2006"))


# We only want one label
ts = Timeseries(features=data_features[0:6], labels=data_labels[0])
print(ts)
