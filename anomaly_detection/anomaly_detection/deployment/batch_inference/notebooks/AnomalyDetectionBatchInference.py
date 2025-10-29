# Databricks notebook source
##################################################################################
# Anomaly Detection Batch Inference Notebook
#
# This notebook loads a trained anomaly detection model from Unity Catalog and
# performs batch inference on an input table using Spark UDFs.
#
# Parameters:
# * model_name (required):           - Full Unity Catalog model name (e.g., pritesh.ib.anom_detection)
# * model_version (optional):        - Model version to use (default: latest)
# * input_table_path (required):     - Input table to score (e.g., pritesh.ib.hft_test_data)
# * output_table_path (required):    - Where to save predictions (e.g., pritesh.ib.hft_predictions)
# * feature_columns (required):      - Comma-separated feature columns (must match training features)
# * has_labels (optional):           - Whether input has labels for evaluation (default: false)
#  
##################################################################################

# COMMAND ----------

# MAGIC %load_ext autoreload
# MAGIC %autoreload 2

# COMMAND ----------

import os
notebook_path =  '/Workspace/' + os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
%cd $notebook_path

# COMMAND ----------

# MAGIC %pip install -r ../../../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1, Notebook arguments
# List of input args needed to run this notebook as a job.
# Provide them via DB widgets or notebook arguments.

# Unity Catalog model name
dbutils.widgets.text(
    "model_name", 
    "pritesh.ib.anom_detection", 
    label="Model Name (Unity Catalog)"
)

# Model version (use "latest" or specific version number)
dbutils.widgets.text(
    "model_version",
    "latest",
    label="Model Version",
)

# Input table to score
dbutils.widgets.text(
    "input_table_path",
    "pritesh.ib.hft_test_data",
    label="Input Table Path",
)

# Output table for predictions
dbutils.widgets.text(
    "output_table_path",
    "pritesh.ib.hft_predictions",
    label="Output Table Path",
)

# Feature columns (must match training)
dbutils.widgets.text(
    "feature_columns",
    "price,volume,bid_price,ask_price,spread,trade_count,volatility,order_imbalance",
    label="Feature columns (comma-separated)",
)

# Whether the input table has labels for evaluation
dbutils.widgets.dropdown("has_labels", "true", ["true", "false"], "Has Labels for Evaluation")

# COMMAND ----------

# DBTITLE 1, Get parameters
model_name = dbutils.widgets.get("model_name")
model_version = dbutils.widgets.get("model_version")
input_table_path = dbutils.widgets.get("input_table_path")
output_table_path = dbutils.widgets.get("output_table_path")
feature_columns_str = dbutils.widgets.get("feature_columns")
feature_columns = [col.strip() for col in feature_columns_str.split(",")]
has_labels = dbutils.widgets.get("has_labels").lower() == "true"

print(f"Model Name: {model_name}")
print(f"Model Version: {model_version}")
print(f"Input Table: {input_table_path}")
print(f"Output Table: {output_table_path}")
print(f"Feature Columns: {feature_columns}")
print(f"Has Labels: {has_labels}")

# COMMAND ----------

# DBTITLE 1, Set MLflow registry to Unity Catalog
import mlflow

mlflow.set_registry_uri('databricks-uc')
print(f"MLflow registry URI: {mlflow.get_registry_uri()}")

# COMMAND ----------

# DBTITLE 1, Get latest model version if needed
from mlflow.tracking import MlflowClient

if model_version == "latest":
    mlflow_client = MlflowClient()
    latest_versions = mlflow_client.get_latest_versions(model_name, stages=["None"])
    
    if not latest_versions:
        # Try without stage filter for UC models
        all_versions = mlflow_client.search_model_versions(f"name='{model_name}'")
        if all_versions:
            # Get the highest version number
            model_version = str(max([int(mv.version) for mv in all_versions]))
        else:
            raise ValueError(f"No versions found for model {model_name}")
    else:
        model_version = latest_versions[0].version
    
    print(f"Using latest model version: {model_version}")
else:
    print(f"Using specified model version: {model_version}")

# COMMAND ----------

# DBTITLE 1, Load the model from Unity Catalog
model_uri = f"models:/{model_name}/{model_version}"
print(f"Loading model from: {model_uri}")

# Load model as PyFunc
model = mlflow.pyfunc.load_model(model_uri)
print(f"✓ Model loaded successfully!")
print(f"Model signature: {model.metadata.signature}")

# COMMAND ----------

# DBTITLE 1, Load input data
print(f"Loading input data from {input_table_path}...")

# Load the input table
if input_table_path.count(".") == 2:
    # Unity Catalog table
    input_df = spark.table(input_table_path)
else:
    # Delta table path
    input_df = spark.read.format("delta").load(input_table_path)

print(f"Input data loaded: {input_df.count():,} records")
print(f"\nInput schema:")
input_df.printSchema()

# Display sample
print("\nSample input data:")
input_df.display()

# COMMAND ----------

# DBTITLE 1, Validate feature columns
# Verify all feature columns exist
available_columns = input_df.columns
missing_columns = [col for col in feature_columns if col not in available_columns]

if missing_columns:
    raise ValueError(f"The following feature columns are missing from input data: {missing_columns}")

print(f"✓ All feature columns found in input data")
print(f"Feature columns: {feature_columns}")

# COMMAND ----------

# DBTITLE 1, Create Spark UDF from model
from pyspark.sql.types import StructType, StructField, DoubleType, BooleanType

# Define the output schema for predictions
# This matches the output from our ensemble model
prediction_schema = StructType([
    StructField("anomaly_score", DoubleType(), False),
    StructField("is_anomaly", BooleanType(), False),
    StructField("isolation_forest_score", DoubleType(), False),
    StructField("lof_score", DoubleType(), False),
    StructField("one_class_svm_score", DoubleType(), False)
])

# Convert model to Spark UDF
predict_udf = mlflow.pyfunc.spark_udf(
    spark=spark,
    model_uri=model_uri,
    result_type=prediction_schema,
    env_manager="local"
)

print(f"✓ Spark UDF created successfully")

# COMMAND ----------

# DBTITLE 1, Apply batch inference
from pyspark.sql.functions import struct, col

print(f"Applying anomaly detection model to {input_df.count():,} records...")

# Create a struct of feature columns for the UDF
feature_struct = struct(*[col(c) for c in feature_columns])

# Apply the UDF to get predictions
predictions_df = input_df.withColumn("prediction", predict_udf(feature_struct))

# Expand the prediction struct into individual columns
predictions_df = predictions_df.withColumn("anomaly_score", col("prediction.anomaly_score")) \
    .withColumn("is_anomaly", col("prediction.is_anomaly")) \
    .withColumn("isolation_forest_score", col("prediction.isolation_forest_score")) \
    .withColumn("lof_score", col("prediction.lof_score")) \
    .withColumn("one_class_svm_score", col("prediction.one_class_svm_score")) \
    .drop("prediction")  # Drop the struct column

print(f"✓ Predictions generated!")
print(f"\nPredictions schema:")
predictions_df.printSchema()

# COMMAND ----------

# DBTITLE 1, Display sample predictions
print("Sample predictions:")
predictions_df.select(
    *feature_columns[:3],  # First few features
    "anomaly_score",
    "is_anomaly",
    "isolation_forest_score",
    "lof_score",
    "one_class_svm_score"
).display()

# COMMAND ----------

# DBTITLE 1, Generate summary statistics
print("=" * 80)
print("ANOMALY DETECTION SUMMARY")
print("=" * 80)

total_records = predictions_df.count()
anomaly_count = predictions_df.filter(col("is_anomaly") == True).count()
normal_count = total_records - anomaly_count
anomaly_rate = (anomaly_count / total_records * 100) if total_records > 0 else 0

print(f"\nTotal Records: {total_records:,}")
print(f"Normal Records: {normal_count:,} ({normal_count/total_records*100:.2f}%)")
print(f"Anomalous Records: {anomaly_count:,} ({anomaly_rate:.2f}%)")

# Get anomaly score statistics
print(f"\nAnomaly Score Statistics:")
predictions_df.select("anomaly_score").summary().show()

# Top anomalies
print(f"\nTop 10 Most Anomalous Records:")
top_anomalies = predictions_df.orderBy(col("anomaly_score").desc()).limit(10)
top_anomalies.select(
    *feature_columns[:3],  # First few features for readability
    "anomaly_score",
    "is_anomaly"
).show(truncate=False)

# COMMAND ----------

# DBTITLE 1, Visualize anomaly score distribution
import matplotlib.pyplot as plt
import pandas as pd

# Sample for visualization (if dataset is large)
sample_size = min(10000, predictions_df.count())
sample_df = predictions_df.sample(fraction=sample_size/predictions_df.count(), seed=42).toPandas()

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Anomaly score distribution
axes[0, 0].hist(sample_df['anomaly_score'], bins=50, edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Anomaly Score')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Anomaly Score Distribution')
axes[0, 0].axvline(x=sample_df['anomaly_score'].quantile(0.9), color='r', linestyle='--', label='90th percentile')
axes[0, 0].legend()

# Box plot by class
if has_labels and 'is_anomaly' in sample_df.columns:
    # Check if there's a label column from input
    label_col = 'is_anomaly'
    # If the original data has a different label column, we'd need to handle that
    sample_df.boxplot(column='anomaly_score', by=label_col, ax=axes[0, 1])
    axes[0, 1].set_xlabel('True Label')
    axes[0, 1].set_ylabel('Anomaly Score')
    axes[0, 1].set_title('Anomaly Score by True Label')
    plt.sca(axes[0, 1])
    plt.xticks([1, 2], ['Normal', 'Anomaly'])
else:
    axes[0, 1].hist(sample_df[sample_df['is_anomaly'] == False]['anomaly_score'], 
                    bins=30, alpha=0.5, label='Predicted Normal', edgecolor='black')
    axes[0, 1].hist(sample_df[sample_df['is_anomaly'] == True]['anomaly_score'], 
                    bins=30, alpha=0.5, label='Predicted Anomaly', edgecolor='black')
    axes[0, 1].set_xlabel('Anomaly Score')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Anomaly Score by Prediction')
    axes[0, 1].legend()

# Individual model scores comparison
axes[1, 0].scatter(sample_df['isolation_forest_score'], sample_df['lof_score'], 
                   c=sample_df['is_anomaly'], cmap='RdYlGn_r', alpha=0.5, s=10)
axes[1, 0].set_xlabel('Isolation Forest Score')
axes[1, 0].set_ylabel('LOF Score')
axes[1, 0].set_title('IF vs LOF Scores')

axes[1, 1].scatter(sample_df['isolation_forest_score'], sample_df['one_class_svm_score'], 
                   c=sample_df['is_anomaly'], cmap='RdYlGn_r', alpha=0.5, s=10)
axes[1, 1].set_xlabel('Isolation Forest Score')
axes[1, 1].set_ylabel('One-Class SVM Score')
axes[1, 1].set_title('IF vs One-Class SVM Scores')

plt.tight_layout()
plt.savefig('batch_inference_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✓ Visualization saved as 'batch_inference_results.png'")

# COMMAND ----------

# DBTITLE 1, Evaluate model performance (if labels available)
if has_labels:
    # Check if the input data has label columns
    label_columns = [c for c in input_df.columns if c in ['is_anomaly', 'anomaly_type', 'label', 'ground_truth']]
    
    if label_columns:
        # Assume the first label-like column is the ground truth
        # If it's 'anomaly_type', convert to boolean
        if 'anomaly_type' in label_columns:
            predictions_with_labels = predictions_df.withColumn(
                'ground_truth',
                col('anomaly_type') != 'normal'
            )
            label_col = 'ground_truth'
        else:
            # Use the existing label column
            label_col = label_columns[0]
            predictions_with_labels = predictions_df
        
        print("\n" + "=" * 80)
        print("MODEL EVALUATION METRICS")
        print("=" * 80)
        
        # Convert to Pandas for sklearn metrics
        eval_df = predictions_with_labels.select(
            col(label_col).alias('true_label'),
            col('is_anomaly').alias('predicted_label'),
            col('anomaly_score')
        ).toPandas()
        
        from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_fscore_support
        
        y_true = eval_df['true_label']
        y_pred = eval_df['predicted_label']
        y_scores = eval_df['anomaly_score']
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly']))
        
        # Confusion matrix
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_true, y_pred)
        print(f"                 Predicted Normal  Predicted Anomaly")
        print(f"Actual Normal    {cm[0][0]:>16}  {cm[0][1]:>17}")
        print(f"Actual Anomaly   {cm[1][0]:>16}  {cm[1][1]:>17}")
        
        # ROC AUC Score
        try:
            roc_auc = roc_auc_score(y_true, y_scores)
            print(f"\nROC AUC Score: {roc_auc:.4f}")
        except Exception as e:
            print(f"\nCould not calculate ROC AUC: {e}")
        
        # Precision, Recall, F1 for anomaly class
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='binary')
        print(f"\nAnomaly Detection Metrics:")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        # Calculate detection rate at different thresholds
        print(f"\nDetection Rate at Different Thresholds:")
        for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:
            predicted_at_threshold = (y_scores >= threshold)
            if y_true.sum() > 0:
                detection_rate = (predicted_at_threshold & y_true).sum() / y_true.sum()
                false_positive_rate = (predicted_at_threshold & ~y_true).sum() / (~y_true).sum()
                print(f"  Threshold {threshold:.1f}: Detection Rate = {detection_rate:.2%}, False Positive Rate = {false_positive_rate:.2%}")
        
        print("\n" + "=" * 80)
    else:
        print("\n⚠ Warning: has_labels=true but no label columns found in input data")
        print(f"Available columns: {input_df.columns}")
        has_labels = False

# COMMAND ----------

# DBTITLE 1, Save predictions to Unity Catalog
print(f"\nSaving predictions to {output_table_path}...")

# Write predictions to output table
predictions_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(output_table_path)

print(f"✓ Predictions saved successfully to {output_table_path}")
print(f"  Total records: {predictions_df.count():,}")
print(f"  Anomalies detected: {predictions_df.filter(col('is_anomaly') == True).count():,}")

# COMMAND ----------

# DBTITLE 1, Summary and next steps
print("\n" + "=" * 80)
print("BATCH INFERENCE COMPLETE")
print("=" * 80)

print(f"\nModel Information:")
print(f"  Model: {model_name}")
print(f"  Version: {model_version}")
print(f"  URI: {model_uri}")

print(f"\nInput/Output:")
print(f"  Input Table: {input_table_path}")
print(f"  Output Table: {output_table_path}")
print(f"  Records Processed: {total_records:,}")

print(f"\nResults:")
print(f"  Anomalies Detected: {anomaly_count:,} ({anomaly_rate:.2f}%)")
print(f"  Normal Records: {normal_count:,} ({normal_count/total_records*100:.2f}%)")

if has_labels:
    print(f"\nModel Performance:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  ROC AUC: {roc_auc:.4f}" if 'roc_auc' in locals() else "  ROC AUC: N/A")

print(f"\nNext Steps:")
print(f"  1. Review the predictions in {output_table_path}")
print(f"  2. Investigate high-scoring anomalies")
print(f"  3. Set up alerting for anomaly detection rate")
print(f"  4. Schedule this notebook for regular batch scoring")

print("\n" + "=" * 80)

# COMMAND ----------

# DBTITLE 1, Return results as task values
dbutils.jobs.taskValues.set("output_table_path", output_table_path)
dbutils.jobs.taskValues.set("total_records", total_records)
dbutils.jobs.taskValues.set("anomaly_count", anomaly_count)
dbutils.jobs.taskValues.set("anomaly_rate", anomaly_rate)
if has_labels and 'f1' in locals():
    dbutils.jobs.taskValues.set("f1_score", float(f1))
    dbutils.jobs.taskValues.set("precision", float(precision))
    dbutils.jobs.taskValues.set("recall", float(recall))

# Return output table path
dbutils.notebook.exit(output_table_path)

