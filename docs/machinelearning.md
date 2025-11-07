# Machine Learning

## Overview

BlueML provides a unified interface for training and deploying multiple model architectures. All models follow the same fit/predict pattern and can be easily compared.

### Available Architectures

#### Linear Models
- **`BlueLinearModel`**: Simple linear regression
- **`BlueRidge`**: Ridge regression with L2 regularization

#### Tree-Based Models
- **`BlueForest`**: Random Forest regressor
- **`BlueGBoost`**: Gradient Boosting regressor  
- **`BlueHGBoost`**: Histogram-based Gradient Boosting (faster for large datasets)

#### Neural Networks
- **`BlueDense`**: Fully connected neural network
- **`BlueLSTM`**: Long Short-Term Memory network for sequential data

#### ONNX Models
- **`BlueOnnx`**: Load and use pre-trained ONNX models

## API Reference

## Core Interface

::: blue_ml.machinelearning.interface
    options:
      heading_level: 3

## Window Generator

::: blue_ml.machinelearning.windowgenerator
    options:
      heading_level: 3

## Base Model Class

::: blue_ml.machinelearning.architectures.base_class.BlueMLModel
    options:
      heading_level: 3

## Regression Models

### Base Regression Model

::: blue_ml.machinelearning.architectures.regression.base_class.BlueRegressionModel
    options:
      heading_level: 4

### Linear Models

::: blue_ml.machinelearning.architectures.regression.linear.BlueLinearModel
    options:
      heading_level: 4

::: blue_ml.machinelearning.architectures.regression.linear.BlueRidge
    options:
      heading_level: 4

### Random Forest

::: blue_ml.machinelearning.architectures.regression.randomforest.BlueForest
    options:
      heading_level: 4

### Gradient Boosting

::: blue_ml.machinelearning.architectures.regression.gradient_boosting.BlueGBoost
    options:
      heading_level: 4

::: blue_ml.machinelearning.architectures.regression.gradient_boosting.BlueHGBoost
    options:
      heading_level: 4

## Keras Models

### Base Keras Classes

::: blue_ml.machinelearning.architectures.keras.base_class.BlueKerasSequential
    options:
      heading_level: 4

::: blue_ml.machinelearning.architectures.keras.base_class.BlueKerasFunctional
    options:
      heading_level: 4

### Keras Model Implementations

::: blue_ml.machinelearning.architectures.keras.keras.BlueLSTM
    options:
      heading_level: 4

::: blue_ml.machinelearning.architectures.keras.keras.BlueDense
    options:
      heading_level: 4

## ONNX Models

::: blue_ml.machinelearning.architectures.onnx.onnx.BlueOnnx
    options:
      heading_level: 3

## Baseline Models

::: blue_ml.machinelearning.architectures.baseline.modelresults.NumericalModelResults
    options:
      heading_level: 3

## Model I/O

::: blue_ml.machinelearning.architectures._io
    options:
      heading_level: 3
