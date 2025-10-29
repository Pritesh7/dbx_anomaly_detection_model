# Databricks notebook source
##################################################################################
# Client/Broker Trading Activity Data Generation Notebook
#
# This notebook generates synthetic client and broker trading activity data with
# realistic patterns and anomalies related to market manipulation and suspicious behavior.
#
# It creates two Unity Catalog tables:
# - pritesh.ib.client_broker_training_data: Unlabeled training data
# - pritesh.ib.client_broker_test_data: Labeled test data with ground truth
#
# Parameters:
# * catalog_name (optional):         - Unity Catalog name (default: "pritesh")
# * schema_name (optional):          - Schema name (default: "ib")
# * num_training_records (optional): - Number of training records (default: 50000)
# * num_test_records (optional):     - Number of test records (default: 10000)
# * anomaly_percentage (optional):   - Percentage of anomalies (default: 10)
# * num_clients (optional):          - Number of clients (default: 1000)
# * num_brokers (optional):          - Number of brokers (default: 50)
#  
##################################################################################

# COMMAND ----------

# DBTITLE 1, Notebook parameters
dbutils.widgets.text("catalog_name", "pritesh", "Catalog Name")
dbutils.widgets.text("schema_name", "ib", "Schema Name")
dbutils.widgets.text("num_training_records", "50000", "Number of Training Records")
dbutils.widgets.text("num_test_records", "10000", "Number of Test Records")
dbutils.widgets.text("anomaly_percentage", "10", "Anomaly Percentage")
dbutils.widgets.text("num_clients", "1000", "Number of Clients")
dbutils.widgets.text("num_brokers", "50", "Number of Brokers")

# COMMAND ----------

# DBTITLE 1, Get parameters
catalog_name = dbutils.widgets.get("catalog_name")
schema_name = dbutils.widgets.get("schema_name")
num_training_records = int(dbutils.widgets.get("num_training_records"))
num_test_records = int(dbutils.widgets.get("num_test_records"))
anomaly_percentage = float(dbutils.widgets.get("anomaly_percentage"))
num_clients = int(dbutils.widgets.get("num_clients"))
num_brokers = int(dbutils.widgets.get("num_brokers"))

print(f"Catalog: {catalog_name}")
print(f"Schema: {schema_name}")
print(f"Training records: {num_training_records:,}")
print(f"Test records: {num_test_records:,}")
print(f"Anomaly percentage: {anomaly_percentage}%")
print(f"Number of clients: {num_clients}")
print(f"Number of brokers: {num_brokers}")

# COMMAND ----------

# DBTITLE 1, Import libraries
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# COMMAND ----------

# DBTITLE 1, Define trading algorithms and entities

# Trading algorithm types
TRADING_ALGOS = [
    'VWAP',           # Volume-Weighted Average Price
    'TWAP',           # Time-Weighted Average Price
    'POV',            # Percentage of Volume
    'Implementation_Shortfall',
    'Market_Making',
    'Statistical_Arbitrage',
    'Pairs_Trading',
    'Dark_Pool',
    'Iceberg',
    'Sniper'
]

# Generate client and broker IDs
clients = [f"CLIENT_{i:04d}" for i in range(1, num_clients + 1)]
brokers = [f"BROKER_{i:02d}" for i in range(1, num_brokers + 1)]

print(f"Clients: {clients[:5]}... ({len(clients)} total)")
print(f"Brokers: {brokers[:5]}... ({len(brokers)} total)")
print(f"Trading Algorithms: {TRADING_ALGOS}")

# COMMAND ----------

# DBTITLE 1, Define data generation functions

def generate_normal_client_broker_data(n, clients, brokers, start_date):
    """
    Generate normal client/broker trading activity.
    """
    data = []
    
    for i in range(n):
        # Random client and broker
        client_id = random.choice(clients)
        broker_id = random.choice(brokers)
        
        # Random trading algorithm
        trading_algo = random.choice(TRADING_ALGOS)
        
        # Timestamp (business days, trading hours)
        days_offset = random.randint(0, 365)
        base_date = start_date + timedelta(days=days_offset)
        # Skip weekends
        while base_date.weekday() >= 5:
            base_date += timedelta(days=1)
        trading_seconds = random.randint(0, int(6.5 * 3600))
        timestamp = base_date + timedelta(hours=9.5) + timedelta(seconds=trading_seconds)
        
        # Trade frequency (trades per day) - normal distribution
        trade_frequency = int(np.random.lognormal(mean=3, sigma=1))
        
        # Average order size (shares) - normal distribution
        avg_order_size = int(np.random.lognormal(mean=7, sigma=1.5))
        
        # Daily volume (total shares)
        daily_volume = avg_order_size * trade_frequency * random.uniform(0.8, 1.2)
        
        # Win rate (0-1) - normal trading performance
        win_rate = np.clip(random.normalvariate(0.52, 0.08), 0.3, 0.7)
        
        # Sharpe ratio (risk-adjusted return) - normal range
        sharpe_ratio = np.clip(random.normalvariate(1.2, 0.5), -0.5, 3.0)
        
        # Max drawdown (negative value) - normal risk
        max_drawdown = -abs(random.normalvariate(0.15, 0.08))
        
        # Order to trade ratio - normal execution
        order_to_trade_ratio = random.uniform(1.5, 3.0)
        
        # Cancel rate (0-1) - normal cancellation behavior
        cancel_rate = random.uniform(0.1, 0.3)
        
        # Time of day (hour) - when the activity occurred
        time_of_day = timestamp.hour + timestamp.minute / 60.0
        
        # Average holding period (minutes)
        avg_holding_period = int(np.random.lognormal(mean=4, sigma=1.5))
        
        # Number of symbols traded
        num_symbols = int(np.random.lognormal(mean=2, sigma=0.8))
        
        data.append({
            'timestamp': timestamp,
            'client_id': client_id,
            'broker_id': broker_id,
            'trading_algo': trading_algo,
            'trade_frequency': trade_frequency,
            'avg_order_size': avg_order_size,
            'daily_volume': int(daily_volume),
            'win_rate': round(win_rate, 4),
            'sharpe_ratio': round(sharpe_ratio, 4),
            'max_drawdown': round(max_drawdown, 4),
            'order_to_trade_ratio': round(order_to_trade_ratio, 4),
            'cancel_rate': round(cancel_rate, 4),
            'time_of_day': round(time_of_day, 2),
            'avg_holding_period': avg_holding_period,
            'num_symbols': num_symbols
        })
    
    return data


def generate_anomalous_client_broker_data(n, clients, brokers, start_date):
    """
    Generate anomalous client/broker trading activity.
    Includes various types of market manipulation and suspicious patterns.
    """
    data = []
    
    anomaly_types = [
        'wash_trading',
        'layering_spoofing',
        'front_running',
        'unusual_algo_switching',
        'suspicious_relationship',
        'excessive_cancellation',
        'pump_and_dump_coordination',
        'off_hours_trading'
    ]
    
    for i in range(n):
        anomaly_type = random.choice(anomaly_types)
        
        client_id = random.choice(clients)
        broker_id = random.choice(brokers)
        trading_algo = random.choice(TRADING_ALGOS)
        
        # Timestamp
        days_offset = random.randint(0, 365)
        base_date = start_date + timedelta(days=days_offset)
        while base_date.weekday() >= 5:
            base_date += timedelta(days=1)
        trading_seconds = random.randint(0, int(6.5 * 3600))
        timestamp = base_date + timedelta(hours=9.5) + timedelta(seconds=trading_seconds)
        
        if anomaly_type == 'wash_trading':
            # Artificial trading to inflate volume
            trade_frequency = int(np.random.lognormal(mean=6, sigma=1))  # Very high frequency
            avg_order_size = int(np.random.lognormal(mean=8, sigma=1))  # Large orders
            daily_volume = avg_order_size * trade_frequency * random.uniform(2.0, 5.0)
            win_rate = random.uniform(0.48, 0.52)  # Break-even (suspicious)
            sharpe_ratio = random.uniform(-0.1, 0.1)  # No real profit
            max_drawdown = -abs(random.normalvariate(0.05, 0.02))  # Low risk
            order_to_trade_ratio = random.uniform(0.8, 1.2)  # Almost all orders execute
            cancel_rate = random.uniform(0.01, 0.1)  # Very low cancellation
            avg_holding_period = int(random.uniform(1, 5))  # Very short holding
            num_symbols = int(random.uniform(1, 3))  # Few symbols
            
        elif anomaly_type == 'layering_spoofing':
            # Fake orders to manipulate price
            trade_frequency = int(np.random.lognormal(mean=5, sigma=1))
            avg_order_size = int(np.random.lognormal(mean=9, sigma=1))
            daily_volume = avg_order_size * trade_frequency * random.uniform(0.5, 1.0)
            win_rate = random.uniform(0.60, 0.75)  # Abnormally high
            sharpe_ratio = random.uniform(2.0, 4.0)  # Suspiciously high
            max_drawdown = -abs(random.normalvariate(0.08, 0.03))
            order_to_trade_ratio = random.uniform(5.0, 15.0)  # Many orders, few trades
            cancel_rate = random.uniform(0.7, 0.95)  # Extremely high cancellation
            avg_holding_period = int(np.random.lognormal(mean=4, sigma=1))
            num_symbols = int(np.random.lognormal(mean=2, sigma=0.8))
            
        elif anomaly_type == 'front_running':
            # Trading ahead of client orders
            trade_frequency = int(np.random.lognormal(mean=4, sigma=1))
            avg_order_size = int(np.random.lognormal(mean=8, sigma=1))
            daily_volume = avg_order_size * trade_frequency * random.uniform(1.0, 2.0)
            win_rate = random.uniform(0.70, 0.85)  # Suspiciously high
            sharpe_ratio = random.uniform(3.0, 5.0)  # Too good to be true
            max_drawdown = -abs(random.normalvariate(0.05, 0.02))  # Very low risk
            order_to_trade_ratio = random.uniform(1.2, 2.0)
            cancel_rate = random.uniform(0.15, 0.35)
            avg_holding_period = int(random.uniform(5, 30))  # Short but strategic
            num_symbols = int(np.random.lognormal(mean=2.5, sigma=1))
            
        elif anomaly_type == 'unusual_algo_switching':
            # Frequent algorithm changes (suspicious adaptation)
            trading_algo = random.choice(TRADING_ALGOS[:3])  # Use unusual algo
            trade_frequency = int(np.random.lognormal(mean=4, sigma=1.5))
            avg_order_size = int(np.random.lognormal(mean=7, sigma=2))
            daily_volume = avg_order_size * trade_frequency * random.uniform(1.5, 3.0)
            win_rate = random.uniform(0.55, 0.70)
            sharpe_ratio = random.uniform(1.5, 3.5)
            max_drawdown = -abs(random.normalvariate(0.12, 0.05))
            order_to_trade_ratio = random.uniform(2.5, 5.0)
            cancel_rate = random.uniform(0.4, 0.7)
            avg_holding_period = int(np.random.lognormal(mean=3, sigma=2))
            num_symbols = int(random.uniform(8, 20))  # Many symbols
            
        elif anomaly_type == 'suspicious_relationship':
            # Coordinated trading between client and broker
            trade_frequency = int(np.random.lognormal(mean=5, sigma=1))
            avg_order_size = int(np.random.lognormal(mean=8, sigma=1.2))
            daily_volume = avg_order_size * trade_frequency * random.uniform(2.0, 4.0)
            win_rate = random.uniform(0.65, 0.80)
            sharpe_ratio = random.uniform(2.5, 4.5)
            max_drawdown = -abs(random.normalvariate(0.08, 0.03))
            order_to_trade_ratio = random.uniform(1.5, 2.5)
            cancel_rate = random.uniform(0.20, 0.40)
            avg_holding_period = int(np.random.lognormal(mean=3.5, sigma=1.5))
            num_symbols = int(random.uniform(3, 8))
            
        elif anomaly_type == 'excessive_cancellation':
            # Quote stuffing / overwhelming the system
            trade_frequency = int(np.random.lognormal(mean=6, sigma=0.8))
            avg_order_size = int(np.random.lognormal(mean=7, sigma=1))
            daily_volume = avg_order_size * trade_frequency * random.uniform(0.3, 0.8)
            win_rate = random.uniform(0.45, 0.55)
            sharpe_ratio = random.uniform(0.5, 1.5)
            max_drawdown = -abs(random.normalvariate(0.15, 0.05))
            order_to_trade_ratio = random.uniform(10.0, 30.0)  # Extreme ratio
            cancel_rate = random.uniform(0.85, 0.98)  # Almost all canceled
            avg_holding_period = int(random.uniform(1, 10))
            num_symbols = int(random.uniform(5, 15))
            
        elif anomaly_type == 'pump_and_dump_coordination':
            # Coordinated market manipulation
            trade_frequency = int(np.random.lognormal(mean=5.5, sigma=1))
            avg_order_size = int(np.random.lognormal(mean=9, sigma=1))
            daily_volume = avg_order_size * trade_frequency * random.uniform(3.0, 8.0)
            win_rate = random.uniform(0.75, 0.90)  # Very high
            sharpe_ratio = random.uniform(4.0, 7.0)  # Extremely high
            max_drawdown = -abs(random.normalvariate(0.10, 0.03))
            order_to_trade_ratio = random.uniform(1.0, 1.5)
            cancel_rate = random.uniform(0.05, 0.20)
            avg_holding_period = int(random.uniform(30, 120))  # Longer holding
            num_symbols = int(random.uniform(1, 3))  # Focus on few symbols
            
        else:  # off_hours_trading
            # Trading at unusual times
            if random.random() < 0.5:
                # Very early
                timestamp = timestamp.replace(hour=7, minute=random.randint(0, 59))
            else:
                # Very late
                timestamp = timestamp.replace(hour=18, minute=random.randint(0, 59))
            
            trade_frequency = int(np.random.lognormal(mean=3, sigma=1))
            avg_order_size = int(np.random.lognormal(mean=8, sigma=1.5))
            daily_volume = avg_order_size * trade_frequency * random.uniform(1.0, 2.0)
            win_rate = random.uniform(0.60, 0.75)
            sharpe_ratio = random.uniform(2.0, 3.5)
            max_drawdown = -abs(random.normalvariate(0.12, 0.04))
            order_to_trade_ratio = random.uniform(2.0, 4.0)
            cancel_rate = random.uniform(0.25, 0.50)
            avg_holding_period = int(np.random.lognormal(mean=4, sigma=1.5))
            num_symbols = int(np.random.lognormal(mean=2, sigma=1))
        
        time_of_day = timestamp.hour + timestamp.minute / 60.0
        
        data.append({
            'timestamp': timestamp,
            'client_id': client_id,
            'broker_id': broker_id,
            'trading_algo': trading_algo,
            'trade_frequency': trade_frequency,
            'avg_order_size': avg_order_size,
            'daily_volume': daily_volume,
            'win_rate': win_rate,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'order_to_trade_ratio': order_to_trade_ratio,
            'cancel_rate': cancel_rate,
            'time_of_day': time_of_day,
            'avg_holding_period': avg_holding_period,
            'num_symbols': num_symbols,
            'anomaly_type': anomaly_type
        })
    
    return data

# COMMAND ----------

# DBTITLE 1, Generate training data (unlabeled)
print(f"Generating {num_training_records:,} training records...")

# Calculate split
num_normal = int(num_training_records * (100 - anomaly_percentage) / 100)
num_anomalous = int(num_training_records - num_normal)

print(f"Normal records: {num_normal:,}")
print(f"Anomalous records: {num_anomalous:,}")

# Start date for data
start_date = datetime.now() - timedelta(days=365)

# Generate data
normal_data = generate_normal_client_broker_data(num_normal, clients, brokers, start_date)
anomalous_data = generate_anomalous_client_broker_data(num_anomalous, clients, brokers, start_date)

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
normal_test_data = generate_normal_client_broker_data(num_normal_test, clients, brokers, start_date)
anomalous_test_data = generate_anomalous_client_broker_data(num_anomalous_test, clients, brokers, start_date)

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

print("\nTrading algorithm distribution:")
print(training_df['trading_algo'].value_counts())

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
training_table_name = f"{catalog_name}.{schema_name}.client_broker_training_data"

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
test_table_name = f"{catalog_name}.{schema_name}.client_broker_test_data"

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
print(f"  - Clients: {num_clients}, Brokers: {num_brokers}")

print(f"\nTest Table: {test_table_name}")
print(f"  - Records: {num_test_records:,}")
print(f"  - Labeled (for evaluation)")
print(f"  - Contains {test_df['is_anomaly'].sum()} anomalies ({test_df['is_anomaly'].sum() / len(test_df) * 100:.2f}%)")

print(f"\nFeature columns for training (numeric only):")
numeric_cols = [col for col in training_df.columns if col not in ['timestamp', 'client_id', 'broker_id', 'trading_algo']]
print(f"  {','.join(numeric_cols)}")

print(f"\nTo train the model, use:")
print(f"  training_data_path = '{training_table_name}'")
print(f"  feature_columns = '{','.join(numeric_cols)}'")

print("\n" + "=" * 80)

# COMMAND ----------

# DBTITLE 1, Quick data preview
print("Training data sample:")
spark.table(training_table_name).display()

print("\nTest data sample:")
spark.table(test_table_name).display()

