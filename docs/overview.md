# Overview

BlueML is a comprehensive library designed for machine learning applications on metocean (meteorological and oceanographic) time series data. The library provides tools for data processing, model training, and analysis workflows, specifically optimized for downscaling numerical weather and ocean models.

## Core Components

### Timeseries

The `Timeseries` class is the central data structure in BlueML, designed to handle both training features (input data) and prediction targets (output data) in a unified way. It explicitly separates **features** and **targets** throughout the entire workflow.

#### Key Concepts

- **Features**: Input variables used for prediction (e.g., global model outputs, historical observations)
- **Targets**: Variables to predict or forecast (e.g., local high-resolution measurements)
- **Attributes**: Metadata attached to each variable (e.g., source, units, measurement type) used for selective transformations

#### Creating Timeseries

You can create a `Timeseries` from various data sources:

```python
import blue_ml


# For model training (this includes the train, validation and test subsets which we split later)
ts = blue_ml.TimeseriesFactory.for_training(
    features=features_df,
    targets=targets_df
)

# For prediction (no targets available yet)
ts = blue_ml.TimeseriesFactory.for_prediction(
    features=new_features_df
)
```

### Transforms and Pipelines

BlueML uses `BluePipeline` to chain multiple transformations:

```python
pipe = blue_ml.BluePipeline([
    # Decompose directional data (e.g., wave direction) into U/V components
    ("spddir2uv", blue_ml.transforms.DecomposeDirections(
        attr_equals={"units": "degree"}
    )),
    
    # Add temporal features
    ('time-of-year', blue_ml.transforms.TimeAsFeature(period='365.25d')),
    
    # Create lagged features for sequential prediction
    ("lag_features", blue_ml.transforms.IncludeLaggedFeatures(
        attr_equals={"source": "Global wave model"}, 
        lags=list(range(-6, 6)),
        replace=True
    )),
    
    # Data cleaning and preparation
    ('cast2float', blue_ml.transforms.CastTransformer(dtype=np.float32)),
    ('drop_nans', blue_ml.transforms.DropNaN()),
])

# Fit on training data and transform
pipe.fit(ts_train)
ts_transformed = pipe.transform(ts_train)
```

#### Attribute-Based Selection

Transformations can target specific variables using metadata attributes:

```python
# Set attributes on variables
ts.set_item_attrs({
    'wave_height': {'source': 'Global wave model', 'units': 'm'},
    'wave_direction': {'source': 'Global wave model', 'units': 'degree'}
})

# Transform only variables matching attributes
blue_ml.transforms.IncludeLaggedFeatures(
    attr_equals={"source": "Global wave model"},
    lags=[-3, -2, -1, 0, 1, 2, 3]
)
```

### Scaling

Separate scalers for features and targets maintain data integrity:

```python
# Scale features
scaler_features = blue_ml.transforms.RobustScaler()
scaled_features = scaler_features.fit_transform(ts_train.features, fixed_names=True)

# Scale targets separately
scaler_targets = blue_ml.transforms.RobustScaler()
scaled_targets = scaler_targets.fit_transform(ts_train.targets, fixed_names=True)

# Combine back into Timeseries
ts_scaled = blue_ml.Timeseries(
    features=scaled_features,
    targets=scaled_targets
)
```

### Machine Learning

BlueML provides a unified interface for multiple model architectures:

```python
# Create models
models = {
    "dense": blue_ml.machinelearning.architectures.BlueDense
        .start_multi()
        .add_multi(64, activation='relu'),
    "forest": blue_ml.machinelearning.architectures.BlueForest(),
    "gboost": blue_ml.machinelearning.architectures.BlueGBoost(),
}

# Train
for model_name, model in models.items():
    model.fit(ts_train_scaled, epochs=10)

# Predict
predictions = model.predict(ts_validation_scaled)

# Inverse transform predictions
predictions_original = scaler_targets.inverse_transform(predictions.targets)
```

#### Supported Models

- **Linear Models**: `BlueLinearModel`, `BlueRidge`
- **Tree-Based**: `BlueForest` (Random Forest), `BlueGBoost`, `BlueHGBoost` (Gradient Boosting)
- **Neural Networks**: `BlueDense`, `BlueLSTM`
- **ONNX**: `BlueOnnx` for deployment and interoperability

### Model Export and Deployment

Models can be exported for operational use:

```python
# Export pipeline
pipe.write("transform_pipeline.zip")

# Export model (automatically converts to ONNX when needed)
model.to_onnx_model().write("model.zip")

# Export scalers
scaler_features.write("scaler_features.zip")
scaler_targets.write("scaler_targets.zip")
```

## Typical Workflow

A complete BlueML workflow for downscaling numerical models:

1. **Load Data**: Import features (global model) and targets (local observations)
   ```python
   ts = blue_ml.Timeseries(features=global_model_data, targets=local_observations)
   ```

2. **Split Data**: Create training, validation, and test sets
    ```python
    from blue_ml.timeseries import train_val_test_split

    ts_train, ts_val, ts_test = train_val_test_split(ts, train_size=0.7, val_size=0.2)

    # or if you are not using the val dataset you can ignore it: 
    ts_train, ts_test = train_val_test_split(ts, train_size=0.7, val_size=None)
    ```

3. **Feature Engineering**: Apply transformations via pipeline
   ```python
   pipe = blue_ml.BluePipeline([...])
   pipe.fit(ts_train)
   ts_train_transformed = pipe.transform(ts_train)
   ```

4. **Scale Data**: Normalize features and targets independently
   ```python
   scaler_features.fit_transform(ts_train.features)
   scaler_targets.fit_transform(ts_train.targets)
   ```

5. **Train Model**: Fit machine learning model
   ```python
   model.fit(ts_train_scaled, epochs=10)
   ```

6. **Validate**: Transform validation data and make predictions
   ```python
   ts_val_transformed = pipe.transform(ts_val)
   predictions = model.predict(ts_val_scaled)
   predictions_unscaled = scaler_targets.inverse_transform(predictions.targets)
   ```

7. **Export**: Save pipeline and model for deployment
   ```python
   pipe.write("pipeline.zip")
   model.to_onnx_model().write("model.zip")
   ```

8. **Predict**: Use trained model on new data for future predictions
    ```python
    ts_new = blue_ml.TimeseriesFactory.for_prediction(features=new_global_model_data)
    ts_new_transformed = pipe.transform(ts_new)
    ts_new_scaled = scaler_features.transform(ts_new_transformed.features)
    predictions = model.predict(ts_new_scaled)
    predictions_final = scaler_targets.inverse_transform(predictions.targets)
    ```

## Key Features

- **Feature-Target Separation**: Explicit separation throughout the entire workflow
- **Attribute-Based Selection**: Apply transformations to specific variables using metadata
- **Pipeline Management**: Chain transformations with fit/transform semantics
- **Multiple Data Sources**: Support for pandas, xarray, mikeio, and numpy
- **Model Flexibility**: Easy comparison of different model architectures
- **Production Ready**: Export pipelines and models for operational deployment


