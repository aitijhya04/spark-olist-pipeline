# tests/unit/test_silver_customers.py
import pytest
from pyspark.sql import SparkSession
from chispa.dataframe_comparer import assert_df_equality
from src.transformation.silver import build_spark, create_silver_customers
from pyspark.sql import Row

@pytest.fixture(scope="module")
def spark():
    spark = build_spark("test_spark")
    yield spark
    spark.stop()

def test_create_silver_customers_minimal(spark, tmp_path):
    # Build a tiny bronze customers file as a delta table
    bronze_dir = str(tmp_path / "customers")
    data = [
        Row(customer_id="c1", customer_city=" Rio ", customer_state="sp", customer_zip_code_prefix="12345"),
        Row(customer_id="c2", customer_city="Sao Paulo", customer_state="SP", customer_zip_code_prefix="23456"),
        Row(customer_id="c1", customer_city=" Rio ", customer_state="sp", customer_zip_code_prefix="12345"), # duplicate
    ]
    df = spark.createDataFrame(data)
    df.write.format("delta").mode("overwrite").save(bronze_dir)

    # Call function (point it to the tmp bronze path and a tmp silver path)
    silver_path = str(tmp_path / "silver_customers")
    out = create_silver_customers(spark, bronze_base=tmp_path.as_posix(), silver_path=silver_path)

    # Expected
    expected = [
        Row(customer_id="c1", customer_city_clean="RIO", customer_state_clean="SP", customer_zip_code_prefix="12345"),
        Row(customer_id="c2", customer_city_clean="SAO PAULO", customer_state_clean="SP", customer_zip_code_prefix="23456"),
    ]
    expected_df = spark.createDataFrame(expected).orderBy("customer_id")
    result_df = spark.read.format("delta").load(silver_path).orderBy("customer_id")

    assert_df_equality(result_df, expected_df, ignore_row_order=True, ignore_column_order=True)
