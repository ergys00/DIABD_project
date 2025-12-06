from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, concat, lit, monotonically_increasing_id,
    length, substring, regexp_extract
)

def main():
    spark = SparkSession.builder \
        .appName("EnronRAGPipeline") \
        .master("spark://spark-master:7077") \
        .config("spark.hadoop.fs.defaultFS", "hdfs://namenode:9000") \
        .getOrCreate()

    input_path = "hdfs://namenode:9000/user/root/input/emails.csv"
    output_path = "file:///opt/spark/shared_data/rag_ready_chunks"

    print(f"--- Starting Pipeline: Reading from {input_path} ---")

    df = spark.read.option("header", "true") \
        .option("multiLine", "true") \
        .option("escape", "\"") \
        .csv(input_path)
    
    df = df.repartition(10)

    df_parsed = df.withColumn("sender", regexp_extract(col("message"), r"From: (.*)", 1)) \
                  .withColumn("subject", regexp_extract(col("message"), r"Subject: (.*)", 1))

    df_clean = df_parsed.filter(
        (col("sender").contains("@enron.com")) &
        (length(col("message")) > 10)
    )

    rag_text_col = concat(
        lit("From: "), col("sender"), lit("\n"),
        lit("Subject: "), col("subject"), lit("\n"),
        lit("Content: "), col("message")
    )

    df_rag = df_clean.withColumn("rag_text", rag_text_col)

    df_final = df_rag.withColumn("rag_text", substring(col("rag_text"), 0, 4000)) \
                     .withColumn("chunk_id", monotonically_increasing_id().cast("string"))

    output_df = df_final.select("chunk_id", "rag_text", "sender", "subject")

    print(f"Final Chunk Count: {output_df.count()}")

    print(f"--- Writing to {output_path} ---")
    output_df.repartition(5).write.mode("overwrite").parquet(output_path)

    print("--- Pipeline Success ---")
    spark.stop()

if __name__ == "__main__":
    main()