# Data Handling

## Overview

BlueML's data handling capabilities center around the `Timeseries` class, which explicitly separates features (inputs) and targets (outputs) throughout the entire workflow. This design ensures clarity when building machine learning models for metocean data.

## API Reference

## Timeseries Factory

::: blue_ml.timeseries.factories.TimeseriesFactory
    options:
      heading_level: 3

## Timeseries

::: blue_ml.timeseries.timeseries.Timeseries
    options:
      heading_level: 3

## Timeseries Data

::: blue_ml.timeseries.timeseries_data.TimeseriesData
    options:
      heading_level: 3

## Timeseries Item

::: blue_ml.timeseries.timeseries_item.TimeseriesItem
    options:
      heading_level: 3

## Timeseries I/O

::: blue_ml.io._timeseries
    options:
      heading_level: 3

## Operations

::: blue_ml.timeseries.operations.modifier.TimeseriesModifier
    options:
      heading_level: 3

::: blue_ml.timeseries.operations.selector.TimeseriesSelector
    options:
      heading_level: 3

::: blue_ml.timeseries.operations.missing_values.MissingValueHandler
    options:
      heading_level: 3

::: blue_ml.timeseries.operations.resampler.TimeseriesResampler
    options:
      heading_level: 3


::: blue_ml.timeseries.operations.splitter.train_val_test_split
    options:
      heading_level: 3