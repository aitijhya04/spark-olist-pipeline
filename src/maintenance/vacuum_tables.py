# src/maintenance/vacuum_tables.py
from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip
from delta.tables import DeltaTable

def build_spark(app_name="OlistMaintenance"):
    builder = SparkSession.builder.appName(app_name) \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def vacuum_path(spark, path, retentionHours=168):
    """
    Run VACUUM on a delta path. retentionHours default is 168 (7 days).
    NOTE: If running on shared storage or in CI you may need to set spark.sql.streaming.forceDeleteTempCheckpointLocation to True or to adapt retention.
    """
    dt = DeltaTable.forPath(spark, path)
    dt.vacuum(retentionHours)   # deletes files older than retentionHours
    print(f"Vacuumed {path} with retentionHours={retentionHours}")

def main():
    spark = build_spark()
    paths = [
        "../delta/bronze/orders",
        "../delta/bronze/order_items",
        "../delta/silver/orders",
        "../delta/gold/daily_sales_by_state"
    ]
    for p in paths:
        try:
            vacuum_path(spark, p, retentionHours=168)
        except Exception as e:
            print(f"Skipping vacuum for {p} due to: {e}")
    spark.stop()

if __name__ == "__main__":
    main()
