# Anomaly Detection Implementation - Summary

## What Was Created

### 1. Main Training Notebook
**File:** `anomaly_detection/anomaly_detection/training/notebooks/TrainAnomalyDetection.py`

A comprehensive Databricks notebook that trains an ensemble anomaly detection model on **any input table**. 

**Key Features:**
- ✅ Ensemble of 3 algorithms: Isolation Forest, Local Outlier Factor, One-Class SVM
- ✅ Works on any table - just specify the feature columns
- ✅ Registers directly to Unity Catalog (NOT MLflow registry)
- ✅ Unsupervised learning (no labels needed)
- ✅ Returns anomaly scores and binary predictions
- ✅ Comprehensive logging and visualization

**Parameters:**
- `training_data_path` - Unity Catalog table or Delta path
- `feature_columns` - Comma-separated list of numeric columns
- `model_name` - UC model name (e.g., `pritesh.ib.anom_detection`)
- `contamination` - Expected anomaly proportion (default: 0.1)
- `experiment_name` - MLflow experiment path
- `env` - Environment (staging/prod)

### 2. HFT Data Generator
**File:** `anomaly_detection/anomaly_detection/training/notebooks/GenerateHFTData.py`

Generates realistic high-frequency trading data with anomalies.

**Creates Tables:**
- `pritesh.ib.hft_training_data` (unlabeled)
- `pritesh.ib.hft_test_data` (labeled for evaluation)

**Features Generated:**
- price, volume, bid_price, ask_price
- spread, trade_count, volatility, order_imbalance
- 50 trading symbols by default
- 100K training + 20K test records

**Anomalies Included:**
- Flash crashes
- Pump and dump schemes
- Volume spikes
- Quote stuffing
- Spoofing patterns
- Unusual spreads

### 3. Client/Broker Data Generator
**File:** `anomaly_detection/anomaly_detection/training/notebooks/GenerateClientBrokerData.py`

Generates realistic client and broker trading activity data.

**Creates Tables:**
- `pritesh.ib.client_broker_training_data` (unlabeled)
- `pritesh.ib.client_broker_test_data` (labeled for evaluation)

**Features Generated:**
- trade_frequency, avg_order_size, daily_volume
- win_rate, sharpe_ratio, max_drawdown
- order_to_trade_ratio, cancel_rate, time_of_day
- avg_holding_period, num_symbols
- Trading algos: VWAP, TWAP, POV, etc.

**Anomalies Included:**
- Wash trading
- Layering/spoofing
- Front running
- Unusual algo switching
- Suspicious client-broker relationships
- Excessive cancellations
- Pump and dump coordination
- Off-hours trading

### 4. Batch Inference Notebook
**File:** `anomaly_detection/anomaly_detection/deployment/batch_inference/notebooks/AnomalyDetectionBatchInference.py`

Performs distributed batch inference on any input table using Spark UDFs.

**Key Features:**
- Loads model from Unity Catalog
- Converts model to Spark UDF for scalability
- Processes large datasets efficiently
- Saves predictions to Unity Catalog
- Generates visualizations and summary statistics
- Evaluates model performance (if labels available)
- Returns task values for workflow integration

**Parameters:**
- `model_name` - UC model name (e.g., `pritesh.ib.anom_detection`)
- `model_version` - Version number or "latest"
- `input_table_path` - Table to score
- `output_table_path` - Where to save predictions
- `feature_columns` - Features used during training
- `has_labels` - Whether to calculate metrics

**Output:**
- Predictions table with anomaly scores and classifications
- Summary statistics (anomaly rate, score distribution)
- Visualizations (score distribution, model comparison)
- Evaluation metrics (precision, recall, F1, ROC-AUC)

## How It Works

### Unsupervised Learning Approach

The model is **truly unsupervised**:
1. ✅ Training data does NOT need labels
2. ✅ Learns patterns from feature distributions alone
3. ✅ Works on ANY table with numeric features
4. ✅ Labels in test data are ONLY for evaluation (not training)

### Ensemble Methodology

The model combines three algorithms with weighted voting:
- **Isolation Forest** (40% weight) - Best for high-dimensional data
- **Local Outlier Factor** (30% weight) - Density-based detection
- **One-Class SVM** (30% weight) - Boundary-based detection

If 2 or more models flag a record as anomalous, it's classified as an anomaly.

### Unity Catalog Integration

The model registers DIRECTLY to Unity Catalog:
```python
mlflow.set_registry_uri('databricks-uc')
mlflow.pyfunc.log_model(
    registered_model_name="pritesh.ib.anom_detection",
    ...
)
```

No manual migration needed!

## Quick Start Guide

### Step 1: Generate Sample Data

Run either data generator notebook:
- `GenerateHFTData.py` for HFT data
- `GenerateClientBrokerData.py` for client/broker data

### Step 2: Train the Model

Run `TrainAnomalyDetection.py` with parameters:

**For HFT Data:**
```python
training_data_path = "pritesh.ib.hft_training_data"
feature_columns = "price,volume,bid_price,ask_price,spread,trade_count,volatility,order_imbalance"
model_name = "pritesh.ib.anom_detection"
```

**For Client/Broker Data:**
```python
training_data_path = "pritesh.ib.client_broker_training_data"
feature_columns = "trade_frequency,avg_order_size,daily_volume,win_rate,sharpe_ratio,max_drawdown,order_to_trade_ratio,cancel_rate,time_of_day,avg_holding_period,num_symbols"
model_name = "pritesh.ib.anom_detection_client_broker"
```

**For ANY Custom Table:**
```python
training_data_path = "your.catalog.table"
feature_columns = "feature1,feature2,feature3"  # Your numeric columns
model_name = "your.catalog.model_name"
```

### Step 3: Run Batch Inference

Run `AnomalyDetectionBatchInference.py` with parameters:

**For HFT Data:**
```python
model_name = "pritesh.ib.anom_detection"
model_version = "latest"
input_table_path = "pritesh.ib.hft_test_data"
output_table_path = "pritesh.ib.hft_predictions"
feature_columns = "price,volume,bid_price,ask_price,spread,trade_count,volatility,order_imbalance"
has_labels = "true"
```

**What it does:**
- Loads model from UC
- Applies predictions to entire table using Spark UDF
- Saves results to `pritesh.ib.hft_predictions`
- Generates summary statistics and visualizations
- Calculates evaluation metrics (precision, recall, F1, ROC-AUC)

**Alternative: Use Model Directly**
```python
import mlflow
mlflow.set_registry_uri('databricks-uc')

# Load model
model = mlflow.pyfunc.load_model("models:/pritesh.ib.anom_detection/1")

# Predict
predictions = model.predict(your_data)
# Returns: anomaly_score, is_anomaly, individual model scores
```

## Key Capabilities

### ✅ Flexibility
- Works on ANY table with numeric features
- No schema requirements beyond numeric columns
- Configurable feature selection

### ✅ Production Ready
- Unity Catalog registration
- Proper model signatures
- Comprehensive logging
- Visualization artifacts

### ✅ Robust Detection
- Ensemble reduces false positives
- Captures multiple anomaly types
- Weighted voting system

### ✅ Easy Evaluation
- Labeled test data for validation
- Multiple metrics (scores, confusion matrix, ROC-AUC)
- Visual distributions

### ✅ Realistic Test Data
- Two complete datasets included
- Multiple anomaly patterns
- Industry-relevant scenarios

## Model Output

```python
{
    'anomaly_score': 0.85,         # Higher = more anomalous (0-1)
    'is_anomaly': True,             # Binary classification
    'isolation_forest_score': 0.82,
    'lof_score': 0.88,
    'one_class_svm_score': 0.84
}
```

## File Structure

```
anomaly_detection/
├── training/
│   └── notebooks/
│       ├── Train.py                           (original - regression model)
│       ├── TrainAnomalyDetection.py           ✨ NEW - ensemble anomaly detection
│       ├── GenerateHFTData.py                 ✨ NEW - HFT data generator
│       └── GenerateClientBrokerData.py        ✨ NEW - client/broker data generator
├── deployment/
│   └── batch_inference/
│       └── notebooks/
│           └── AnomalyDetectionBatchInference.py  ✨ NEW - batch inference with Spark UDF
├── requirements.txt                            (already has all dependencies)
├── ANOMALY_DETECTION_README.md                ✨ NEW - comprehensive guide
└── IMPLEMENTATION_SUMMARY.md                  ✨ NEW - quick reference
```

## Dependencies

All required packages are already in `requirements.txt`:
- mlflow==2.11.3
- scikit-learn>=1.1.1
- pandas==1.5.3
- numpy>=1.23.0
- pyspark~=3.3.0

## Unity Catalog Setup Required

Before running, ensure:

1. **Catalog and schema exist:**
   ```sql
   CREATE CATALOG IF NOT EXISTS pritesh;
   CREATE SCHEMA IF NOT EXISTS pritesh.ib;
   ```

2. **Permissions granted:**
   ```sql
   GRANT USE CATALOG ON CATALOG pritesh TO <your-user>;
   GRANT USE SCHEMA ON SCHEMA ib TO <your-user>;
   GRANT CREATE MODEL ON SCHEMA ib TO <your-user>;
   ```

## What Makes This Special

1. **True Flexibility**: Can train on ANY table - not limited to specific schemas
2. **No Labels Needed**: Unsupervised learning discovers anomalies automatically
3. **Ensemble Power**: Combines 3 algorithms for better accuracy
4. **UC Integration**: Direct registration to Unity Catalog (no MLflow registry)
5. **Complete Solution**: Includes data generation, training, and evaluation
6. **Realistic Data**: Two industry-relevant datasets with multiple anomaly types

## Example Use Cases

### Use Case 1: Detect HFT Anomalies
```python
# Generate HFT data
GenerateHFTData.py -> pritesh.ib.hft_training_data

# Train model
TrainAnomalyDetection.py with HFT features -> pritesh.ib.anom_detection

# Detect flash crashes, spoofing, pump-and-dump
```

### Use Case 2: Detect Trading Manipulation
```python
# Generate client/broker data
GenerateClientBrokerData.py -> pritesh.ib.client_broker_training_data

# Train model
TrainAnomalyDetection.py with client/broker features -> pritesh.ib.anom_detection_client_broker

# Detect wash trading, front running, layering
```

### Use Case 3: Custom Anomaly Detection
```python
# Use your own table
training_data_path = "your.catalog.custom_table"
feature_columns = "your,custom,features"

# Train model
TrainAnomalyDetection.py -> your.catalog.custom_model

# Detect anomalies in YOUR data
```

## Next Steps

1. **Run Data Generators**: Create sample data to test with
2. **Train Models**: Run training notebook on both datasets
3. **Evaluate**: Use test data to validate performance
4. **Customize**: Adjust for your specific use case
5. **Deploy**: Use in production workflows

## Questions?

See `ANOMALY_DETECTION_README.md` for:
- Detailed usage instructions
- API reference
- Troubleshooting guide
- Best practices
- Advanced customization

---

**Status:** ✅ Implementation Complete
**Files Created:** 5 notebooks + 2 documentation files
  - TrainAnomalyDetection.py
  - GenerateHFTData.py
  - GenerateClientBrokerData.py
  - AnomalyDetectionBatchInference.py ⭐ NEW
  - ANOMALY_DETECTION_README.md
  - IMPLEMENTATION_SUMMARY.md
  
**Ready to Run:** Yes
**Unity Catalog Namespace:** pritesh.ib.anom_detection

