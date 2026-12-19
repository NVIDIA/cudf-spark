#!/usr/bin/env python3
"""job-58-shape benchmark data generator (CPU Spark, plugin disabled).

Writes parquet fact + dim tables for the job-58 analog join workload:
  - fact `f`: SCALE * 421.8M rows x 25 cols (id, 13 join keys, 11 payloads)
  - 8 dims: d1..d8 (dim_id + 5 attrs each), base sizes chosen so the 13-join
    job-58 shape keeps its stage structure (see job58_run.py):

    join  stage  kind                 dim  key
      1   s21    BHJ Inner            d1(2M)   k1a
      2   s21    BHJ LeftOuter        d2(5M)   k2a
      3   s26    ShuffledAsymHJ LO    d3(791M) k3a   (stock spine)
      4   s26    BHJ LeftOuter        d4(1M)   k4a
      5   s26    BHJ LeftOuter        d5(10M)  k5a
      6   s42    ShuffledAsymHJ LO    d6(60M)  k6a   (stock spine)
      7   s42    BHJ LeftOuter        d7(3M)   k7a
      8   s42    BHJ LeftOuter        d8(2M)   k8a
      9   s42    BHJ LeftOuter        d7(3M)   k7b
     10   s42    BHJ LeftOuter        d8(2M)   k8b
     11   s54    ShuffledSymHJ Inner  d6(60M)  k6b   (stock spine)
     12   s54    BHJ LeftOuter        d2(5M)   k2b
     13   s54    BHJ LeftOuter        d1(2M)   k1b

  Sum of dim base sizes = 874M rows; the largest single dim is 791M
  (matches the job-58 "8 dims up to 791M rows" shape).

Keys are deterministic functions of the row id with a mild skew profile:
  - uniform modulo mapping for most joins,
  - k3a carries a hot-key bias (1% of fact rows map to dim row 0) so the
    duplicate-build-side handling of a lookup dim is exercised,
  - k7a/k8a are dense (1:1 lookup) per the job-58 fact-map shape.
Recorded in results/step5_job58_ab.md as generator provenance.

Usage (via the dispatcher, plugin disabled for pure-CPU generation):
  cudf-spark run --app=bench/job58_gen.py --spark-version=355 \
    --spark-conf=spark.rapids.sql.enabled=false \
    --spark-conf=spark.cudf.sql.operatorChainSelection.enabled=false \
    --spark-conf=job58.scale=0.03125 \
    --spark-conf=job58.out=/workspace/join-chain-bench/data
"""
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Base (1x) row counts.
FACT_ROWS = 421_800_000
DIM_ROWS = {"d1": 2_000_000, "d2": 5_000_000, "d3": 791_000_000, "d4": 1_000_000,
            "d5": 10_000_000, "d6": 60_000_000, "d7": 3_000_000, "d8": 2_000_000}

# Multiplicative modular keys (deterministic, cheap, no shuffle).
P1 = 2654435761
P2 = 40503


def gen_fact(spark, out, scale):
    n = int(FACT_ROWS * scale)
    df = spark.range(0, n, numPartitions=max(24, min(512, n // 4_000_000))).select(
        F.col("id").cast("long").alias("id"),
        # 13 join keys
        ((F.col("id") * P1) % 2_000_000).cast("int").alias("k1a"),
        ((F.col("id") * P2 + 7) % 2_000_000).cast("int").alias("k1b"),
        ((F.col("id") * 3) % 5_000_000).cast("int").alias("k2a"),
        ((F.col("id") * 5 + 11) % 5_000_000).cast("int").alias("k2b"),
        # k3a: 1% hot key at 0, rest uniform over the 791M dim
        F.when((F.col("id") % 100) == 0, F.lit(0))
        .otherwise(((F.col("id") * P1) % 791_000_000).cast("long")).cast("long").alias("k3a"),
        ((F.col("id") * 7) % 1_000_000).cast("int").alias("k4a"),
        ((F.col("id") * 11) % 10_000_000).cast("int").alias("k5a"),
        ((F.col("id") * 13) % 60_000_000).cast("long").alias("k6a"),
        ((F.col("id") * 17 + 3) % 60_000_000).cast("long").alias("k6b"),
        # dense 1:1 lookups for the second s42 lookups
        ((F.col("id") * 19) % 3_000_000).cast("int").alias("k7a"),
        ((F.col("id") * 23 + 5) % 3_000_000).cast("int").alias("k7b"),
        ((F.col("id") * 29) % 2_000_000).cast("int").alias("k8a"),
        ((F.col("id") * 31 + 9) % 2_000_000).cast("int").alias("k8b"),
        # 11 payloads: 4 int, 3 long, 2 float, 2 double
        ((F.col("id") * 37) % 65536).cast("int").alias("p1"),
        ((F.col("id") * 41) % 65536).cast("int").alias("p2"),
        ((F.col("id") * 43) % 65536).cast("int").alias("p3"),
        ((F.col("id") * 47) % 65536).cast("int").alias("p4"),
        ((F.col("id") * 53) % 1_000_000_000).cast("long").alias("p5"),
        ((F.col("id") * 59) % 1_000_000_000).cast("long").alias("p6"),
        ((F.col("id") * 61) % 1_000_000_000).cast("long").alias("p7"),
        F.sin(F.col("id").cast("double") * 0.001).alias("p8").cast("float"),
        F.cos(F.col("id").cast("double") * 0.001).alias("p9").cast("float"),
        F.sqrt((F.col("id") % 10_000).cast("double")).alias("p10"),
        ((F.col("id") % 100000) * 0.5).alias("p11"),
    )
    (df.write.mode("overwrite").parquet(f"{out}/scale_{scale}/fact"))
    print(f"GEN fact rows={n} scale={scale}")


def gen_dim(spark, out, scale, name):
    n = max(1000, int(DIM_ROWS[name] * scale))
    df = spark.range(0, n, numPartitions=max(8, min(192, n // 2_000_000))).select(
        F.col("id").cast("long").alias("dim_id"),
        ((F.col("id") * 3) % 4096).cast("int").alias("a1"),
        ((F.col("id") * 5) % 4096).cast("int").alias("a2"),
        ((F.col("id") * 7) % 100000).cast("long").alias("a3"),
        F.sin(F.col("id").cast("double") * 0.01).alias("a4").cast("float"),
        ((F.col("id") % 50000) * 0.25).alias("a5"),
    )
    (df.write.mode("overwrite").parquet(f"{out}/scale_{scale}/{name}"))
    print(f"GEN {name} rows={n} scale={scale}")


def main():
    argv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    out = argv.get("job58.out", "/workspace/join-chain-bench/data")
    scale = float(argv.get("job58.scale", "0.03125"))
    spark = SparkSession.builder.appName("job58-gen").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    gen_fact(spark, out, scale)
    for name in sorted(DIM_ROWS):
        gen_dim(spark, out, scale, name)
    print("GEN DONE")


if __name__ == "__main__":
    main()
