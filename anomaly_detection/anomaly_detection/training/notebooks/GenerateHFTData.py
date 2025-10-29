# Databricks notebook source
##################################################################################
# High-Frequency Trading Data Generation Notebook
#
# This notebook generates synthetic high-frequency trading (HFT) data with realistic
# patterns and anomalies for testing the anomaly detection model.
#
# It creates two Unity Catalog tables:
# - pritesh.ib.hft_training_data: Unlabeled training data (90% normal, 10% anomalies)
# - pritesh.ib.hft_test_data: Labeled test data with ground truth for evaluation
#
# Parameters:
# * catalog_name (optional):        - Unity Catalog name (default: "pritesh")
# * schema_name (optional):         - Schema name (default: "ib")
# * num_training_records (optional): - Number of training records (default: 100000)
# * num_test_records (optional):    - Number of test records (default: 20000)
# * anomaly_percentage (optional):  - Percentage of anomalies (default: 10)
# * num_symbols (optional):         - Number of trading symbols (default: 50)
#  
##################################################################################

# COMMAND ----------

# DBTITLE 1, Notebook parameters
dbutils.widgets.text("catalog_name", "pritesh", "Catalog Name")
dbutils.widgets.text("schema_name", "ib", "Schema Name")
dbutils.widgets.text("num_training_records", "100000", "Number of Training Records")
dbutils.widgets.text("num_test_records", "20000", "Number of Test Records")
dbutils.widgets.text("anomaly_percentage", "10", "Anomaly Percentage")
dbutils.widgets.text("num_symbols", "50", "Number of Symbols")

# COMMAND ----------

# DBTITLE 1, Get parameters
catalog_name = dbutils.widgets.get("catalog_name")
schema_name = dbutils.widgets.get("schema_name")
num_training_records = int(dbutils.widgets.get("num_training_records"))
num_test_records = int(dbutils.widgets.get("num_test_records"))
anomaly_percentage = float(dbutils.widgets.get("anomaly_percentage"))
num_symbols = int(dbutils.widgets.get("num_symbols"))

print(f"Catalog: {catalog_name}")
print(f"Schema: {schema_name}")
print(f"Training records: {num_training_records:,}")
print(f"Test records: {num_test_records:,}")
print(f"Anomaly percentage: {anomaly_percentage}%")
print(f"Number of symbols: {num_symbols}")

# COMMAND ----------

# DBTITLE 1, Import libraries
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# COMMAND ----------

# DBTITLE 1, Define data generation functions

def generate_symbols(n):
    """Generate realistic stock symbols."""
    prefixes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
                'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    symbols = []
    for i in range(n):
        length = random.choice([3, 4])
        symbol = ''.join(random.choices(prefixes, k=length))
        symbols.append(symbol)
    return symbols


def generate_normal_hft_data(n, symbols, start_date):
    """
    Generate normal high-frequency trading patterns.
    """
    data = []
    
    for i in range(n):
        # Random symbol
        symbol = random.choice(symbols)
        
        # Realistic timestamp (trading hours: 9:30 AM - 4:00 PM EST)
        days_offset = random.randint(0, 365)
        base_date = start_date + timedelta(days=days_offset)
        trading_seconds = random.randint(0, int(6.5 * 3600))  # 6.5 hours of trading
        timestamp = base_date + timedelta(hours=9.5) + timedelta(seconds=trading_seconds)
        
        # Base price for the symbol (between $10 and $500)
        base_price = random.uniform(10, 500)
        
        # Normal price movement (small variations)
        price = base_price + random.normalvariate(0, base_price * 0.02)
        
        # Normal volume (log-normal distribution)
        volume = int(np.random.lognormal(mean=8, sigma=1.5))
        
        # Bid-ask spread (typically 0.01 - 0.1% of price)
        spread = price * random.uniform(0.0001, 0.001)
        bid_price = price - spread / 2
        ask_price = price + spread / 2
        
        # Trade count (normal trading activity)
        trade_count = int(np.random.lognormal(mean=3, sigma=1))
        
        # Volatility (normal range)
        volatility = random.uniform(0.01, 0.05)
        
        # Order imbalance (balanced in normal conditions)
        order_imbalance = random.normalvariate(0, 0.2)
        
        data.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'price': round(price, 2),
            'volume': volume,
            'bid_price': round(bid_price, 2),
            'ask_price': round(ask_price, 2),
            'spread': round(spread, 4),
            'trade_count': trade_count,
            'volatility': round(volatility, 4),
            'order_imbalance': round(order_imbalance, 4)
        })
    
    return data


def generate_anomalous_hft_data(n, symbols, start_date):
    """
    Generate anomalous high-frequency trading patterns.
    Includes various types of market manipulation and unusual events.
    """
    data = []
    
    anomaly_types = [
        'flash_crash',
        'pump_and_dump',
        'volume_spike',
        'quote_stuffing',
        'spoofing',
        'unusual_spread'
    ]
    
    for i in range(n):
        anomaly_type = random.choice(anomaly_types)
        symbol = random.choice(symbols)
        
        # Timestamp
        days_offset = random.randint(0, 365)
        base_date = start_date + timedelta(days=days_offset)
        trading_seconds = random.randint(0, int(6.5 * 3600))
        timestamp = base_date + timedelta(hours=9.5) + timedelta(seconds=trading_seconds)
        
        base_price = random.uniform(10, 500)
        
        if anomaly_type == 'flash_crash':
            # Sudden dramatic price drop
            price = base_price * random.uniform(0.5, 0.8)
            volume = int(np.random.lognormal(mean=10, sigma=1.5))  # Higher volume
            spread = price * random.uniform(0.005, 0.02)  # Wider spread
            trade_count = int(np.random.lognormal(mean=5, sigma=1))
            volatility = random.uniform(0.15, 0.30)  # Very high volatility
            order_imbalance = random.uniform(-0.8, -0.5)  # Heavy sell pressure
            
        elif anomaly_type == 'pump_and_dump':
            # Artificial price inflation
            price = base_price * random.uniform(1.3, 2.0)
            volume = int(np.random.lognormal(mean=11, sigma=1))  # Unusually high volume
            spread = price * random.uniform(0.002, 0.01)
            trade_count = int(np.random.lognormal(mean=6, sigma=1))
            volatility = random.uniform(0.10, 0.20)
            order_imbalance = random.uniform(0.5, 0.9)  # Heavy buy pressure
            
        elif anomaly_type == 'volume_spike':
            # Unusual volume with normal price
            price = base_price + random.normalvariate(0, base_price * 0.02)
            volume = int(np.random.lognormal(mean=12, sigma=1))  # Extreme volume
            spread = price * random.uniform(0.0001, 0.001)
            trade_count = int(np.random.lognormal(mean=7, sigma=1))
            volatility = random.uniform(0.03, 0.08)
            order_imbalance = random.uniform(-0.4, 0.4)
            
        elif anomaly_type == 'quote_stuffing':
            # Excessive quote updates (high trade count, low volume)
            price = base_price + random.normalvariate(0, base_price * 0.01)
            volume = int(np.random.lognormal(mean=6, sigma=1))  # Normal volume
            spread = price * random.uniform(0.0001, 0.0005)  # Very tight spread
            trade_count = int(np.random.lognormal(mean=8, sigma=0.5))  # Excessive trades
            volatility = random.uniform(0.001, 0.01)  # Low volatility
            order_imbalance = random.uniform(-0.2, 0.2)
            
        elif anomaly_type == 'spoofing':
            # Fake orders (high order imbalance, low execution)
            price = base_price + random.normalvariate(0, base_price * 0.015)
            volume = int(np.random.lognormal(mean=7, sigma=1))
            spread = price * random.uniform(0.001, 0.003)
            trade_count = int(np.random.lognormal(mean=2, sigma=1))  # Low trade count
            volatility = random.uniform(0.02, 0.06)
            order_imbalance = random.choice([random.uniform(-0.9, -0.7), random.uniform(0.7, 0.9)])
            
        else:  # unusual_spread
            # Abnormally wide bid-ask spread
            price = base_price + random.normalvariate(0, base_price * 0.02)
            volume = int(np.random.lognormal(mean=8, sigma=1))
            spread = price * random.uniform(0.01, 0.05)  # Very wide spread
            trade_count = int(np.random.lognormal(mean=2, sigma=1))  # Low trade count
            volatility = random.uniform(0.05, 0.12)
            order_imbalance = random.uniform(-0.3, 0.3)
        
        bid_price = price - spread / 2
        ask_price = price + spread / 2
        
        data.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'price': round(price, 2),
            'volume': volume,
            'bid_price': round(bid_price, 2),
            'ask_price': round(ask_price, 2),
            'spread': round(spread, 4),
            'trade_count': trade_count,
            'volatility': round(volatility, 4),
            'order_imbalance': round(order_imbalance, 4),
            'anomaly_type': anomaly_type
        })
    
    return data

# COMMAND ----------

# DBTITLE 1, Generate training data (unlabeled)
print(f"Generating {num_training_records:,} training records...")

# Generate symbols
symbols = generate_symbols(num_symbols)
print(f"Using {num_symbols} symbols: {symbols[:10]}...")

# Calculate split
num_normal = int(num_training_records * (100 - anomaly_percentage) / 100)
num_anomalous = int(num_training_records - num_normal)

print(f"Normal records: {num_normal:,}")
print(f"Anomalous records: {num_anomalous:,}")

# Start date for data
start_date = datetime.now() - timedelta(days=365)

# Generate data
normal_data = generate_normal_hft_data(num_normal, symbols, start_date)
anomalous_data = generate_anomalous_hft_data(num_anomalous, symbols, start_date)

# Remove anomaly_type label from anomalous data (keep it unlabeled for training)
for record in anomalous_data:
    record.pop('anomaly_type', None)

# Combine and shuffle
training_data = normal_data + anomalous_data
random.shuffle(training_data)

# Create DataFrame
training_df = pd.DataFrame(training_data)
print(f"\nTraining data shape: {training_df.shape}")
print(training_df.head())

# COMMAND ----------

# DBTITLE 1, Generate test data (labeled)
print(f"\nGenerating {num_test_records:,} test records...")

# Calculate split
num_normal_test = int(num_test_records * (100 - anomaly_percentage) / 100)
num_anomalous_test = int(num_test_records - num_normal_test)

print(f"Normal records: {num_normal_test:,}")
print(f"Anomalous records: {num_anomalous_test:,}")

# Generate data
normal_test_data = generate_normal_hft_data(num_normal_test, symbols, start_date)
anomalous_test_data = generate_anomalous_hft_data(num_anomalous_test, symbols, start_date)

# Add labels
for record in normal_test_data:
    record['is_anomaly'] = False
    record['anomaly_type'] = 'normal'

for record in anomalous_test_data:
    record['is_anomaly'] = True
    # anomaly_type already present

# Combine and shuffle
test_data = normal_test_data + anomalous_test_data
random.shuffle(test_data)

# Create DataFrame
test_df = pd.DataFrame(test_data)
print(f"\nTest data shape: {test_df.shape}")
print(f"Test anomalies: {test_df['is_anomaly'].sum()} ({test_df['is_anomaly'].sum() / len(test_df) * 100:.2f}%)")
print(test_df.head())

# COMMAND ----------

# DBTITLE 1, Display data statistics
print("=" * 80)
print("TRAINING DATA STATISTICS")
print("=" * 80)
print(training_df.describe())

print("\n" + "=" * 80)
print("TEST DATA STATISTICS")
print("=" * 80)
print(test_df.describe())

print(f"\nAnomaly distribution in test data:")
print(test_df['anomaly_type'].value_counts())

# COMMAND ----------

# DBTITLE 1, Create or ensure catalog and schema exist
# Create catalog if it doesn't exist
spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog_name}")
print(f"Catalog '{catalog_name}' is ready")

# Create schema if it doesn't exist
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog_name}.{schema_name}")
print(f"Schema '{catalog_name}.{schema_name}' is ready")

# COMMAND ----------

# DBTITLE 1, Save training data to Unity Catalog
training_table_name = f"{catalog_name}.{schema_name}.hft_training_data"

print(f"Saving training data to {training_table_name}...")

# Convert to Spark DataFrame
training_spark_df = spark.createDataFrame(training_df)

# Write to Unity Catalog as a Delta table
training_spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(training_table_name)

print(f"✓ Training data saved successfully to {training_table_name}")
print(f"  Records: {training_spark_df.count():,}")

# COMMAND ----------

# DBTITLE 1, Save test data to Unity Catalog
test_table_name = f"{catalog_name}.{schema_name}.hft_test_data"

print(f"Saving test data to {test_table_name}...")

# Convert to Spark DataFrame
test_spark_df = spark.createDataFrame(test_df)

# Write to Unity Catalog as a Delta table
test_spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(test_table_name)

print(f"✓ Test data saved successfully to {test_table_name}")
print(f"  Records: {test_spark_df.count():,}")
print(f"  Anomalies: {test_spark_df.filter('is_anomaly = true').count():,}")

# COMMAND ----------

# DBTITLE 1, Summary
print("\n" + "=" * 80)
print("DATA GENERATION COMPLETE")
print("=" * 80)
print(f"\nTraining Table: {training_table_name}")
print(f"  - Records: {num_training_records:,}")
print(f"  - Unlabeled (for unsupervised learning)")
print(f"  - Contains ~{anomaly_percentage}% anomalies")

print(f"\nTest Table: {test_table_name}")
print(f"  - Records: {num_test_records:,}")
print(f"  - Labeled (for evaluation)")
print(f"  - Contains {test_df['is_anomaly'].sum()} anomalies ({test_df['is_anomaly'].sum() / len(test_df) * 100:.2f}%)")

print(f"\nFeature columns for training:")
feature_cols = [col for col in training_df.columns if col != 'timestamp']
print(f"  {','.join(feature_cols)}")

print(f"\nTo train the model, use:")
print(f"  training_data_path = '{training_table_name}'")
print(f"  feature_columns = '{','.join([c for c in feature_cols if c != 'symbol'])}'")

print("\n" + "=" * 80)

# COMMAND ----------

# DBTITLE 1, Quick data preview
print("Training data sample:")
spark.table(training_table_name).display()

print("\nTest data sample:")
spark.table(test_table_name).display()

