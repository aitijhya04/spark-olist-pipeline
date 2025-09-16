# src/benchmark/join_benchmark.py
import time
import os
from pyspark.sql.functions import broadcast, col
from delta import configure_spark_with_delta_pip
from transformation.silver import build_spark, read_bronze

EXPLAINS_DIR = "logs/explains"
TIMES_DIR = "logs/times"

os.makedirs(EXPLAINS_DIR, exist_ok=True)
os.makedirs(TIMES_DIR, exist_ok=True)

def save_explain(df, fname):
    with open(fname, "w") as f:
        f.write(df._jdf.queryExecution().toString())  # fallback if formatted is not available
        try:
            f.write("\n\n--- formatted explain ---\n")
            f.write(df._jdf.queryExecution().toString())  # same; some environments don't provide formatted
        except Exception:
            pass

def run_broadcast_vs_shuffle(spark, output_prefix="broadcast_vs_shuffle"):
    # Load silver (assumes silver already created)
    customers = spark.read.format("delta").load("../delta/silver/customers")
    orders = spark.read.format("delta").load("../delta/silver/orders")
    order_items = spark.read.format("delta").load("../delta/silver/order_items")

    # enforce small customers broadcasting scenario
    customers_count = customers.count()

    # 1) Broadcast join
    start = time.time()
    df_broadcast = orders.join(broadcast(customers), "customer_id").join(order_items, "order_id")
    # Trigger an action and time
    _ = df_broadcast.count()
    t_broadcast = time.time() - start
    save_explain(df_broadcast, f"{EXPLAINS_DIR}/{output_prefix}_broadcast_explain.txt")
    with open(f"{TIMES_DIR}/{output_prefix}_times.txt", "a") as f:
        f.write(f"broadcast_time_seconds: {t_broadcast}\n")

    # 2) Shuffle join (no broadcast hint)
    # To strongly favour shuffle, we can set the autoBroadcastJoinThreshold to -1 temporarily
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", -1)
    start = time.time()
    df_shuffle = orders.join(customers, "customer_id").join(order_items, "order_id")
    _ = df_shuffle.count()
    t_shuffle = time.time() - start
    save_explain(df_shuffle, f"{EXPLAINS_DIR}/{output_prefix}_shuffle_explain.txt")
    with open(f"{TIMES_DIR}/{output_prefix}_times.txt", "a") as f:
        f.write(f"shuffle_time_seconds: {t_shuffle}\n")

    # reset broadcast threshold
    spark.conf.unset("spark.sql.autoBroadcastJoinThreshold")

    return {"broadcast": t_broadcast, "shuffle": t_shuffle}

def measure_salting_effect(spark, salt_buckets_list=[1, 5, 10], output_prefix="salting_test"):
    """
    salt_buckets_list: [1] means no salt (salt column is constant or not used).
    For each bucket count we will create salted order_items and join on seller_id+salt.
    """
    order_items = spark.read.format("delta").load("../delta/silver/order_items")
    # need sellers silver which should have a 'salt' col when created with create_silver_sellers
    sellers = spark.read.format("delta").load("../delta/silver/sellers")

    results = {}
    for buckets in salt_buckets_list:
        # Prepare salted copies
        if buckets == 1:
            # No salting - join on seller_id directly
            left = order_items
            right = sellers.drop("salt")
            join_cond = ["seller_id"]
            label = "no_salt"
        else:
            # expand seller side to have salt 0..buckets-1 (simulate salted keys on both sides)
            from pyspark.sql.functions import expr
            # create salt column on order_items (hash % buckets)
            left = order_items.withColumn("salt", (col("seller_id").cast("string").substr(1,10)).cast("string"))  # cheap placeholder
            # create right side with explicit salt column present (we created sellers with salt earlier)
            right = sellers.withColumn("salt", (col("salt") % buckets))
            join_cond = ["seller_id", "salt"]
            label = f"salt_{buckets}"

        df = left.join(right, join_cond)
        start = time.time()
        _ = df.count()
        elapsed = time.time() - start
        save_explain(df, f"{EXPLAINS_DIR}/{output_prefix}_{label}_explain.txt")
        with open(f"{TIMES_DIR}/{output_prefix}_times.txt", "a") as f:
            f.write(f"{label}: {elapsed}\n")
        results[label] = elapsed
    return results

def main():
    spark = build_spark("OlistJoinBenchmark")
    # ensure silver exists
    print("Running broadcast vs shuffle benchmark...")
    bs = run_broadcast_vs_shuffle(spark)
    print("Broadcast vs Shuffle times:", bs)
    print("Measuring salting effect ...")
    s = measure_salting_effect(spark, salt_buckets_list=[1,5,10])
    print("Salting results:", s)
    spark.stop()

if __name__ == "__main__":
    main()
