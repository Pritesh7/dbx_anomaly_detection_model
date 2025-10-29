# Anomaly Detection Model - Implementation Guide

This guide provides comprehensive documentation for the ensemble anomaly detection model that can be trained on any input table and registered in Unity Catalog.

## Overview

The implementation includes three Databricks notebooks:

1. **TrainAnomalyDetection.py** - Main training notebook with ensemble model
2. **GenerateHFTData.py** - High-frequency trading data generator
3. **GenerateClientBrokerData.py** - Client/broker trading activity data generator

## Architecture

### Ensemble Model Design

The anomaly detection model uses an **ensemble approach** combining three unsupervised algorithms:

- **Isolation Forest** (40% weight) - Tree-based isolation, best for high-dimensional data
- **Local Outlier Factor** (30% weight) - Density-based detection
- **One-Class SVM** (30% weight) - Boundary-based detection

**Key Benefits:**
- Works on **any numeric input table** (no labels required)
- Reduces false positives through ensemble voting
- Captures different types of anomalies
- Robust and generalizable

### Why This Approach?

Unsupervised learning is ideal for flexible anomaly detection because:
1. **No labels needed during training** - learns patterns from features alone
2. **Adapts to any table** - only requires numeric features
3. **Discovers unknown anomalies** - not limited to predefined patterns

## Getting Started

### Prerequisites

1. **Databricks Workspace** with Unity Catalog enabled
2. **Permissions**:
   ```sql
   GRANT CREATE MODEL ON SCHEMA ib TO <your-user>;
   GRANT USE SCHEMA ON SCHEMA ib TO <your-user>;
   GRANT USE CATALOG ON CATALOG pritesh TO <your-user>;
   ```
3. **Unity Catalog Structure**:
   - Catalog: `pritesh`
   - Schema: `ib`

### Installation

All required packages are already in `requirements.txt`:
- mlflow
- scikit-learn
- pandas
- numpy

## Usage

### Step 1: Generate Sample Data

#### Option A: High-Frequency Trading Data

Run the `GenerateHFTData.py` notebook to create HFT data:

```python
# Parameters (configurable via widgets)
catalog_name = "pritesh"
schema_name = "ib"
num_training_records = 100000
num_test_records = 20000
anomaly_percentage = 10
num_symbols = 50
```

**Generated Tables:**
- `pritesh.ib.hft_training_data` - Unlabeled training data
- `pritesh.ib.hft_test_data` - Labeled test data (for evaluation)

**Features:**
- `price` - Trade price
- `volume` - Trade volume
- `bid_price` - Bid price
- `ask_price` - Ask price
- `spread` - Bid-ask spread
- `trade_count` - Number of trades
- `volatility` - Price volatility
- `order_imbalance` - Buy/sell imbalance

**Anomaly Types:**
- Flash crashes
- Pump and dump schemes
- Volume spikes
- Quote stuffing
- Spoofing
- Unusual spreads

#### Option B: Client/Broker Trading Data

Run the `GenerateClientBrokerData.py` notebook to create client/broker data:

```python
# Parameters (configurable via widgets)
catalog_name = "pritesh"
schema_name = "ib"
num_training_records = 50000
num_test_records = 10000
anomaly_percentage = 10
num_clients = 1000
num_brokers = 50
```

**Generated Tables:**
- `pritesh.ib.client_broker_training_data` - Unlabeled training data
- `pritesh.ib.client_broker_test_data` - Labeled test data

**Features:**
- `trade_frequency` - Trades per day
- `avg_order_size` - Average order size
- `daily_volume` - Total daily volume
- `win_rate` - Win rate (0-1)
- `sharpe_ratio` - Risk-adjusted return
- `max_drawdown` - Maximum drawdown
- `order_to_trade_ratio` - Order/trade ratio
- `cancel_rate` - Cancellation rate
- `time_of_day` - Trading time
- `avg_holding_period` - Average holding time
- `num_symbols` - Number of symbols traded

**Anomaly Types:**
- Wash trading
- Layering/spoofing
- Front running
- Unusual algo switching
- Suspicious client-broker relationships
- Excessive cancellations
- Pump and dump coordination
- Off-hours trading

### Step 2: Train the Anomaly Detection Model

Run the `TrainAnomalyDetection.py` notebook:

#### For HFT Data:

```python
# Parameters
training_data_path = "pritesh.ib.hft_training_data"
feature_columns = "price,volume,bid_price,ask_price,spread,trade_count,volatility,order_imbalance"
experiment_name = "/dev-anomaly-detection-hft-experiment"
model_name = "pritesh.ib.anom_detection"
contamination = 0.1
```

#### For Client/Broker Data:

```python
# Parameters
training_data_path = "pritesh.ib.client_broker_training_data"
feature_columns = "trade_frequency,avg_order_size,daily_volume,win_rate,sharpe_ratio,max_drawdown,order_to_trade_ratio,cancel_rate,time_of_day,avg_holding_period,num_symbols"
experiment_name = "/dev-anomaly-detection-client-broker-experiment"
model_name = "pritesh.ib.anom_detection_client_broker"
contamination = 0.1
```

#### For Any Custom Table:

```python
# Parameters
training_data_path = "your_catalog.your_schema.your_table"
feature_columns = "feature1,feature2,feature3"  # Your numeric columns
experiment_name = "/your-experiment-name"
model_name = "your_catalog.your_schema.your_model_name"
contamination = 0.1  # Expected anomaly proportion
```

### Step 3: Model Output

The notebook will:
1. Train the ensemble model
2. Log metrics and artifacts to MLflow
3. Register the model in Unity Catalog (NOT MLflow registry)
4. Return model URI and version

**Model Output Schema:**
```python
{
    'anomaly_score': float,        # 0-1 (higher = more anomalous)
    'is_anomaly': bool,             # Binary prediction
    'isolation_forest_score': float,
    'lof_score': float,
    'one_class_svm_score': float
}
```

## Model Inference

### Option 1: Batch Inference Notebook (Recommended)

The easiest way to perform batch inference is using the dedicated notebook:

**File**: `anomaly_detection/anomaly_detection/deployment/batch_inference/notebooks/AnomalyDetectionBatchInference.py`

Run this notebook with parameters:

```python
# For HFT data
model_name = "pritesh.ib.anom_detection"
model_version = "latest"  # or specific version like "1"
input_table_path = "pritesh.ib.hft_test_data"
output_table_path = "pritesh.ib.hft_predictions"
feature_columns = "price,volume,bid_price,ask_price,spread,trade_count,volatility,order_imbalance"
has_labels = "true"  # Set to false if no ground truth labels
```

**What it does:**
- ✅ Loads model from Unity Catalog
- ✅ Converts to Spark UDF for distributed inference
- ✅ Processes entire table efficiently
- ✅ Saves predictions to Unity Catalog
- ✅ Generates summary statistics and visualizations
- ✅ Calculates evaluation metrics (if labels available)
- ✅ Returns results as task values for workflow integration

### Option 2: Using the Registered Model Directly

```python
import mlflow

# Set registry to Unity Catalog
mlflow.set_registry_uri('databricks-uc')

# Load the model
model_uri = "models:/pritesh.ib.anom_detection/1"
model = mlflow.pyfunc.load_model(model_uri)

# Prepare input data (must match training features)
input_data = spark.table("pritesh.ib.hft_test_data") \
    .select("price", "volume", "bid_price", "ask_price", 
            "spread", "trade_count", "volatility", "order_imbalance") \
    .toPandas()

# Make predictions
predictions = model.predict(input_data)
print(predictions.head())
```

### Option 3: Manual Batch Inference with Spark UDF

```python
from pyspark.sql.functions import struct, col
from pyspark.sql.types import StructType, StructField, DoubleType, BooleanType

# Load test data
test_df = spark.table("pritesh.ib.hft_test_data")

# Define prediction schema
prediction_schema = StructType([
    StructField("anomaly_score", DoubleType(), False),
    StructField("is_anomaly", BooleanType(), False),
    StructField("isolation_forest_score", DoubleType(), False),
    StructField("lof_score", DoubleType(), False),
    StructField("one_class_svm_score", DoubleType(), False)
])

# Register model as UDF
predict_udf = mlflow.pyfunc.spark_udf(
    spark, 
    model_uri=model_uri,
    result_type=prediction_schema
)

# Apply predictions
feature_columns = ["price", "volume", "bid_price", "ask_price", 
                   "spread", "trade_count", "volatility", "order_imbalance"]
predictions_df = test_df.withColumn(
    "prediction",
    predict_udf(struct(*[col(c) for c in feature_columns]))
)

# Expand prediction struct
predictions_df = predictions_df \
    .withColumn("anomaly_score", col("prediction.anomaly_score")) \
    .withColumn("is_anomaly", col("prediction.is_anomaly")) \
    .drop("prediction")

predictions_df.display()
```

## Model Evaluation

If you have labeled test data, evaluate the model:

```python
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Load test data with labels
test_data = spark.table("pritesh.ib.hft_test_data").toPandas()

# Get features and labels
X_test = test_data[feature_columns.split(",")]
y_test = test_data['is_anomaly']

# Make predictions
predictions = model.predict(X_test)

# Evaluate
print("Classification Report:")
print(classification_report(y_test, predictions['is_anomaly']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions['is_anomaly']))

print(f"\nROC AUC Score: {roc_auc_score(y_test, predictions['anomaly_score']):.4f}")
```

## Key Features

### 1. Flexible Feature Selection
- Specify any numeric columns as features
- Automatic validation and preprocessing
- Missing value handling

### 2. Unity Catalog Integration
- Direct registration via `mlflow.set_registry_uri('databricks-uc')`
- No manual migration from MLflow registry
- Full UC governance and lineage

### 3. Ensemble Predictions
- Weighted voting across three algorithms
- Individual model scores available
- Robust to different anomaly types

### 4. Comprehensive Logging
- Model parameters and metrics
- Visualization artifacts
- Model signature for schema validation

## Customization

### Adjust Contamination Parameter

The `contamination` parameter controls the expected proportion of anomalies:

```python
contamination = 0.05  # Expect 5% anomalies (stricter)
contamination = 0.15  # Expect 15% anomalies (more lenient)
```

### Modify Ensemble Weights

Edit the `predict` method in `EnsembleAnomalyDetector`:

```python
# Current weights: 40% IF, 30% LOF, 30% SVM
ensemble_score = (
    0.4 * if_scores_norm + 
    0.3 * lof_scores_norm + 
    0.3 * svm_scores_norm
)

# Example: Give more weight to LOF
ensemble_score = (
    0.3 * if_scores_norm + 
    0.5 * lof_scores_norm + 
    0.2 * svm_scores_norm
)
```

### Add More Algorithms

Extend the `EnsembleAnomalyDetector` class with additional models:

```python
from sklearn.covariance import EllipticEnvelope

self.elliptic_envelope = EllipticEnvelope(contamination=self.contamination)
self.elliptic_envelope.fit(X_scaled)
```

## Workflow Integration

### Using Databricks Workflows

Create a workflow that:
1. Generates data (optional)
2. Trains the model
3. Validates performance
4. Deploys to production

Example workflow YAML:

```yaml
resources:
  jobs:
    anomaly_detection_training:
      name: "Anomaly Detection Training"
      tasks:
        - task_key: "train_model"
          notebook_task:
            notebook_path: "training/notebooks/TrainAnomalyDetection"
            base_parameters:
              training_data_path: "pritesh.ib.hft_training_data"
              feature_columns: "price,volume,bid_price,ask_price,spread,trade_count,volatility,order_imbalance"
              model_name: "pritesh.ib.anom_detection"
              contamination: "0.1"
```

## Troubleshooting

### Issue: "Model not found in Unity Catalog"

**Solution:** Ensure you've set the registry URI before loading:
```python
mlflow.set_registry_uri('databricks-uc')
```

### Issue: "Permission denied"

**Solution:** Grant necessary UC permissions:
```sql
GRANT USE CATALOG ON CATALOG pritesh TO <your-user>;
GRANT USE SCHEMA ON SCHEMA ib TO <your-user>;
GRANT CREATE MODEL ON SCHEMA ib TO <your-user>;
```

### Issue: "Feature columns not found"

**Solution:** Verify column names match exactly:
```python
spark.table("pritesh.ib.hft_training_data").columns
```

## Best Practices

1. **Data Quality**: Ensure numeric features are clean and properly scaled
2. **Feature Selection**: Use domain knowledge to select relevant features
3. **Contamination Tuning**: Adjust based on expected anomaly rate
4. **Regular Retraining**: Retrain periodically as patterns evolve
5. **Monitoring**: Track anomaly detection rate in production
6. **Validation**: Always validate on labeled test data when available

## Additional Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Unity Catalog Model Registry](https://docs.databricks.com/machine-learning/manage-model-lifecycle/index.html)
- [Scikit-learn Anomaly Detection](https://scikit-learn.org/stable/modules/outlier_detection.html)

## Summary

This implementation provides a **production-ready**, **flexible** anomaly detection solution that:
- ✅ Works on **any input table** with numeric features
- ✅ Uses **ensemble learning** for robust detection
- ✅ Registers directly in **Unity Catalog**
- ✅ Requires **no labels** for training (unsupervised)
- ✅ Includes **realistic sample datasets** for testing
- ✅ Provides **comprehensive evaluation** capabilities

The model can be trained on HFT data, client/broker data, or any custom dataset by simply specifying the table path and feature columns.

