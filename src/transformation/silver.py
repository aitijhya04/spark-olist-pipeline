# src/transformation/silver.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import upper, trim, col, hash, to_timestamp
from delta import configure_spark_with_delta_pip

def build_spark(app_name="OlistPipeline"):
    builder = SparkSession.builder.appName(app_name) \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def read_bronze(spark, table_name, bronze_base="../delta/bronze"):
    return spark.read.format("delta").load(f"{bronze_base}/{table_name}")

def create_silver_customers(spark, bronze_base="../delta/bronze", silver_path="../delta/silver/customers"):
    customers_df = read_bronze(spark, "customers", bronze_base)
    silver_customers = customers_df.select(
        col("customer_id"),
        upper(trim(col("customer_city"))).alias("customer_city_clean"),
        upper(trim(col("customer_state"))).alias("customer_state_clean"),
        col("customer_zip_code_prefix")
    ).dropDuplicates(["customer_id"])
    silver_customers.write.format("delta").mode("overwrite").save(silver_path)
    return silver_customers

def create_silver_sellers(spark, bronze_base="../delta/bronze", silver_path="../delta/silver/sellers", salt_buckets=10):
    sellers_df = read_bronze(spark, "sellers", bronze_base)
    silver_sellers = sellers_df.select(
        col("seller_id"),
        upper(trim(col("seller_city"))).alias("seller_city_clean"),
        upper(trim(col("seller_state"))).alias("seller_state_clean"),
        col("seller_zip_code_prefix")
    ).dropDuplicates(["seller_id"]) \
     .withColumn("salt", (hash(col("seller_id")) % salt_buckets))
    silver_sellers.write.format("delta").mode("overwrite").save(silver_path)
    return silver_sellers

def create_silver_orders(spark, bronze_base="../delta/bronze", silver_path="../delta/silver/orders"):
    orders_df = read_bronze(spark, "orders", bronze_base)
    silver_orders = orders_df.select(
        col("order_id"),
        col("customer_id"),
        to_timestamp(col("order_purchase_timestamp")).alias("order_purchase_timestamp"),
        col("order_status")
    ).dropDuplicates(["order_id"])
    silver_orders.write.format("delta").mode("overwrite").save(silver_path)
    return silver_orders

def create_silver_order_items(spark, bronze_base="../delta/bronze", silver_path="../delta/silver/order_items"):
    order_items_df = read_bronze(spark, "order_items", bronze_base)
    silver_order_items = order_items_df.select(
        col("order_id"),
        col("order_item_id"),
        col("product_id"),
        col("seller_id"),
        col("price"),
        col("freight_value")
    ).dropDuplicates(["order_id", "order_item_id"])
    silver_order_items.write.format("delta").mode("overwrite").save(silver_path)
    return silver_order_items
