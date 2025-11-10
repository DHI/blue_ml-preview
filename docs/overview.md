# Overview

BlueML is a comprehensive library designed for machine learning applications on metocean (meteorological and oceanographic) time series data. The library provides tools for data processing, model training, and analysis workflows.

## Core Components

### Timeseries
#### Understanding the Core Classes

BlueML uses three main classes for organizing timeseries data, each serving a specific purpose:

- **`TimeseriesItem`**: The fundamental unit representing a single timeseries with its associated metadata. Each item must define **features** (input variables) and **targets** (variables to predict). Think of this as a single dataset or observation station.

- **`TimeseriesData`**: A collection of multiple `TimeseriesItem` objects. This allows you to work with data from multiple locations, sensors, or related timeseries simultaneously while maintaining their individual properties.

- **`Timeseries`**: The main interface that wraps `TimeseriesData` and provides high-level methods for data manipulation, preprocessing, and model preparation. This is typically the entry point for most workflows and includes utilities for splitting data, applying transformations, and generating training windows.

All three classes require you to specify which columns are **features** and which are **targets**, ensuring clear separation between input and output variables throughout your analysis pipeline.

The timeseries module also provides specialized data structures and utilities for handling time-indexed data. It includes:

- **Data Management**: Store, manipulate, and organize time series datasets
- **Preprocessing**: Clean, transform, and prepare data for analysis
- **Pipeline Operations**: Chain multiple data transformations together

### Machine Learning
The machine learning module offers a unified interface for building and training predictive models. It supports:

- **Multiple Model Types**: Linear models, tree-based models (Random Forest, Gradient Boosting), neural networks (Keras/LSTM), and ONNX models
- **Window Generation**: Create sliding windows for sequential data modeling
- **Model Management**: Save, load, and deploy trained models
- **Baseline Models**: Compare against simple baseline predictions

### Analysis
The analysis module provides tools for evaluating model performance and understanding results:

- **Performance Metrics**: Calculate accuracy, error statistics, and model quality measures
- **Visualization**: Generate plots comparing predictions with observations
- **Statistical Analysis**: Assess model behavior across different conditions

## Typical Workflow

1. **Load and prepare data** using the Timeseries API
2. **Apply transformations** via the preprocessing and pipeline tools
3. **Train models** using the Machine Learning interface
4. **Evaluate results** with the Analysis tools
5. **Deploy models** for operational predictions


