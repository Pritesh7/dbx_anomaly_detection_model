# Databricks notebook source
##################################################################################
# Anomaly Detection Model Training Notebook
#
# This notebook trains an ensemble anomaly detection model that works on any input table.
# It uses three unsupervised algorithms: Isolation Forest, Local Outlier Factor, and One-Class SVM.
# The model is registered in Unity Catalog (not MLflow model registry).
#
# Parameters:
# * env (required):                 - Environment the notebook is run in (staging, or prod). Defaults to "staging".
# * training_data_path (required)   - Path to the training data (Delta table or Unity Catalog table).
# * feature_columns (required)      - Comma-separated list of columns to use as features.
# * experiment_name (required)      - MLflow experiment name for the training runs.
# * model_name (required)           - Three-level name (<catalog>.<schema>.<model_name>) to register the trained model in Unity Catalog.
# * contamination (optional)        - Expected proportion of anomalies in the dataset (default: 0.1).
#  
##################################################################################

# COMMAND ----------

# MAGIC %load_ext autoreload
# MAGIC %autoreload 2

# COMMAND ----------

# import os
# notebook_path =  '/Workspace/' + os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
# %cd $notebook_path

# COMMAND ----------

# MAGIC %pip install -r ../../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1, Notebook arguments
# List of input args needed to run this notebook as a job.
# Provide them via DB widgets or notebook arguments.

# Notebook Environment
dbutils.widgets.dropdown("env", "staging", ["staging", "prod"], "Environment Name")
env = dbutils.widgets.get("env")

# Path to the training data
dbutils.widgets.text(
    "training_data_path",
    "pritesh.ib.hft_training_data",
    label="Path to the training data",
)

# Feature columns to use for training
dbutils.widgets.text(
    "feature_columns",
    "price,volume,bid_price,ask_price,spread,trade_count,volatility,order_imbalance",
    label="Feature columns (comma-separated)",
)

# MLflow experiment name
dbutils.widgets.text(
    "experiment_name",
    f"/dev-anomaly-detection-experiment",
    label="MLflow experiment name",
)

# Unity Catalog registered model name
dbutils.widgets.text(
    "model_name", 
    "pritesh.ib.anom_detection", 
    label="Full (Three-Level) Model Name"
)

# Contamination parameter (expected proportion of anomalies)
dbutils.widgets.text(
    "contamination",
    "0.1",
    label="Contamination (expected anomaly proportion)",
)

# COMMAND ----------

# DBTITLE 1,Define input and output variables
training_data_path = dbutils.widgets.get("training_data_path")
feature_columns_str = dbutils.widgets.get("feature_columns")
feature_columns = [col.strip() for col in feature_columns_str.split(",")]
experiment_name = dbutils.widgets.get("experiment_name")
model_name = dbutils.widgets.get("model_name")
contamination = float(dbutils.widgets.get("contamination"))

print(f"Training data path: {training_data_path}")
print(f"Feature columns: {feature_columns}")
print(f"Experiment name: {experiment_name}")
print(f"Model name: {model_name}")
print(f"Contamination: {contamination}")

# COMMAND ----------

# DBTITLE 1, Set experiment and Unity Catalog
import mlflow

mlflow.set_experiment(experiment_name)
# Set registry URI to Unity Catalog (not MLflow model registry)
mlflow.set_registry_uri('databricks-uc')

print(f"MLflow registry URI: {mlflow.get_registry_uri()}")

# COMMAND ----------

# DBTITLE 1, Load raw data
# Load data from Delta table or Unity Catalog table
if training_data_path.count(".") == 2:
    # Unity Catalog table (catalog.schema.table)
    training_df = spark.table(training_data_path)
else:
    # Delta table path
    training_df = spark.read.format("delta").load(training_data_path)

print(f"Total records: {training_df.count()}")
print(f"Schema:")
training_df.printSchema()
training_df.display()

# COMMAND ----------

# DBTITLE 1, Validate and select features
# Validate that all specified feature columns exist
available_columns = training_df.columns
missing_columns = [col for col in feature_columns if col not in available_columns]

if missing_columns:
    raise ValueError(f"The following feature columns are missing from the data: {missing_columns}")

# Select only the feature columns and convert to Pandas
data = training_df.select(feature_columns).toPandas()

print(f"Selected features: {feature_columns}")
print(f"Training data shape: {data.shape}")
print(f"\nFeature statistics:")
print(data.describe())

# Check for missing values
missing_counts = data.isnull().sum()
if missing_counts.sum() > 0:
    print(f"\nWarning: Missing values detected:")
    print(missing_counts[missing_counts > 0])
    print("Filling missing values with column means...")
    data = data.fillna(data.mean())

# COMMAND ----------

# DBTITLE 1, Define Ensemble Anomaly Detection Model
import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler


class EnsembleAnomalyDetector(mlflow.pyfunc.PythonModel):
    """
    Ensemble anomaly detection model combining three unsupervised algorithms:
    1. Isolation Forest - tree-based isolation
    2. Local Outlier Factor - density-based detection
    3. One-Class SVM - boundary-based detection
    
    The ensemble combines predictions using weighted voting for robust anomaly detection.
    """
    
    def __init__(self, contamination=0.1):
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.isolation_forest = None
        self.lof = None
        self.one_class_svm = None
        self.feature_names = None
        
    def fit(self, X):
        """
        Train all three models on the data.
        Note: These are unsupervised models, so no labels are used during training.
        """
        # Store feature names
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        
        # Scale the features
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"Training Isolation Forest...")
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
        self.isolation_forest.fit(X_scaled)
        
        print(f"Training Local Outlier Factor...")
        self.lof = LocalOutlierFactor(
            contamination=self.contamination,
            novelty=True,  # Enable predict method
            n_neighbors=20,
            n_jobs=-1
        )
        self.lof.fit(X_scaled)
        
        print(f"Training One-Class SVM...")
        self.one_class_svm = OneClassSVM(
            nu=self.contamination,  # nu is similar to contamination
            kernel='rbf',
            gamma='auto'
        )
        self.one_class_svm.fit(X_scaled)
        
        print(f"Ensemble training complete!")
        return self
    
    def predict(self, context, model_input):
        """
        Make predictions using the ensemble of models.
        Returns a DataFrame with anomaly scores and predictions.
        """
        # Convert to numpy if needed
        if isinstance(model_input, pd.DataFrame):
            X = model_input.values
        else:
            X = model_input
            
        # Scale the features
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from each model (-1 = anomaly, 1 = normal)
        if_pred = self.isolation_forest.predict(X_scaled)
        lof_pred = self.lof.predict(X_scaled)
        svm_pred = self.one_class_svm.predict(X_scaled)
        
        # Get anomaly scores (lower = more anomalous)
        if_scores = self.isolation_forest.score_samples(X_scaled)
        lof_scores = self.lof.score_samples(X_scaled)
        svm_scores = self.one_class_svm.score_samples(X_scaled)
        
        # Normalize scores to [0, 1] range (higher = more anomalous)
        if_scores_norm = 1 / (1 + np.exp(if_scores))  # Sigmoid transformation
        lof_scores_norm = 1 / (1 + np.exp(lof_scores))
        svm_scores_norm = 1 / (1 + np.exp(svm_scores))
        
        # Ensemble voting: if 2 or more models predict anomaly, classify as anomaly
        ensemble_pred = np.where(
            (if_pred == -1).astype(int) + 
            (lof_pred == -1).astype(int) + 
            (svm_pred == -1).astype(int) >= 2,
            True,  # Anomaly
            False  # Normal
        )
        
        # Ensemble score: weighted average of normalized scores
        # Give more weight to Isolation Forest as it's most robust
        ensemble_score = (
            0.4 * if_scores_norm + 
            0.3 * lof_scores_norm + 
            0.3 * svm_scores_norm
        )
        
        # Create output DataFrame
        results = pd.DataFrame({
            'anomaly_score': ensemble_score,
            'is_anomaly': ensemble_pred,
            'isolation_forest_score': if_scores_norm,
            'lof_score': lof_scores_norm,
            'one_class_svm_score': svm_scores_norm
        })
        
        return results

# COMMAND ----------

# DBTITLE 1, Train the ensemble model
print(f"Training ensemble anomaly detection model with contamination={contamination}")
print(f"Training on {len(data)} samples with {len(feature_columns)} features")

ensemble_model = EnsembleAnomalyDetector(contamination=contamination)
ensemble_model.fit(data)

print("\nModel training completed successfully!")

# COMMAND ----------

# DBTITLE 1, Test the model on training data
# Make predictions on a sample of the training data
sample_size = min(1000, len(data))
sample_data = data.sample(n=sample_size, random_state=42)
predictions = ensemble_model.predict(None, sample_data)

print(f"Predictions on {sample_size} samples:")
print(predictions.describe())
print(f"\nDetected anomalies: {predictions['is_anomaly'].sum()} ({predictions['is_anomaly'].sum() / len(predictions) * 100:.2f}%)")
print(f"\nTop 10 highest anomaly scores:")
print(predictions.nlargest(10, 'anomaly_score'))

# COMMAND ----------

# DBTITLE 1, Visualize anomaly distribution
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Ensemble anomaly score distribution
axes[0, 0].hist(predictions['anomaly_score'], bins=50, edgecolor='black')
axes[0, 0].set_xlabel('Anomaly Score')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Ensemble Anomaly Score Distribution')
axes[0, 0].axvline(x=predictions['anomaly_score'].quantile(0.9), color='r', linestyle='--', label='90th percentile')
axes[0, 0].legend()

# Isolation Forest scores
axes[0, 1].hist(predictions['isolation_forest_score'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 1].set_xlabel('Score')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Isolation Forest Score Distribution')

# LOF scores
axes[1, 0].hist(predictions['lof_score'], bins=50, edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Score')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Local Outlier Factor Score Distribution')

# One-Class SVM scores
axes[1, 1].hist(predictions['one_class_svm_score'], bins=50, edgecolor='black', alpha=0.7)
axes[1, 1].set_xlabel('Score')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('One-Class SVM Score Distribution')

plt.tight_layout()
plt.savefig('anomaly_score_distributions.png', dpi=150, bbox_inches='tight')
plt.show()

# COMMAND ----------

# DBTITLE 1, Helper function for model versioning
from mlflow.tracking import MlflowClient


def get_latest_model_version(model_name):
    """Get the latest version number of a model in Unity Catalog."""
    latest_version = 1
    mlflow_client = MlflowClient()
    try:
        for mv in mlflow_client.search_model_versions(f"name='{model_name}'"):
            version_int = int(mv.version)
            if version_int > latest_version:
                latest_version = version_int
    except Exception as e:
        print(f"Note: Could not retrieve existing versions (model may not exist yet): {e}")
        latest_version = 1
    return latest_version

# COMMAND ----------

# DBTITLE 1, Log model to Unity Catalog
# Take the first few rows as the model input example
input_example = data.head(5)

# Start MLflow run and log the model
with mlflow.start_run() as run:
    # Log parameters
    mlflow.log_param("contamination", contamination)
    mlflow.log_param("feature_columns", feature_columns)
    mlflow.log_param("n_features", len(feature_columns))
    mlflow.log_param("training_samples", len(data))
    mlflow.log_param("model_type", "ensemble_anomaly_detection")
    mlflow.log_param("algorithms", "IsolationForest,LOF,OneClassSVM")
    
    # Log metrics from sample predictions
    mlflow.log_metric("sample_anomaly_rate", predictions['is_anomaly'].sum() / len(predictions))
    mlflow.log_metric("sample_mean_score", predictions['anomaly_score'].mean())
    mlflow.log_metric("sample_max_score", predictions['anomaly_score'].max())
    
    # Log the visualization
    mlflow.log_artifact('anomaly_score_distributions.png')
    
    # Define model signature
    from mlflow.models.signature import infer_signature
    signature = infer_signature(input_example, predictions)
    
    # Log the model to Unity Catalog
    print(f"Logging model to Unity Catalog: {model_name}")
    mlflow.pyfunc.log_model(
        artifact_path="anomaly_detection_model",
        python_model=ensemble_model,
        input_example=input_example,
        signature=signature,
        registered_model_name=model_name,
        pip_requirements=[
            f"mlflow=={mlflow.__version__}",
            "scikit-learn>=1.1.1",
            "pandas>=1.5.0",
            "numpy>=1.23.0"
        ]
    )
    
    run_id = run.info.run_id
    print(f"Model logged successfully! Run ID: {run_id}")

# COMMAND ----------

# DBTITLE 1, Return model information
# Get the latest model version
model_version = get_latest_model_version(model_name)
model_uri = f"models:/{model_name}/{model_version}"

print(f"\n{'='*60}")
print(f"MODEL REGISTRATION SUCCESSFUL")
print(f"{'='*60}")
print(f"Model Name: {model_name}")
print(f"Model Version: {model_version}")
print(f"Model URI: {model_uri}")
print(f"Registry: Unity Catalog (databricks-uc)")
print(f"Run ID: {run_id}")
print(f"{'='*60}\n")

# Set task values for downstream tasks
dbutils.jobs.taskValues.set("model_uri", model_uri)
dbutils.jobs.taskValues.set("model_name", model_name)
dbutils.jobs.taskValues.set("model_version", model_version)
dbutils.jobs.taskValues.set("run_id", run_id)

# Return model URI
dbutils.notebook.exit(model_uri)

