import math
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml import Pipeline


def get_spark(app_name: str = "FlightDelayPrediction") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.local.dir", "C:/spark-tmp")
        .getOrCreate()
    )


def load_and_clean(spark: SparkSession, data_dir: str, sample_fraction: float = 1.0):
    flights = (
        spark.read.csv(f"{data_dir}/flights.csv", header=True, inferSchema=True)
        .filter("CANCELLED = 0 AND DIVERTED = 0")
        .filter("ARRIVAL_DELAY IS NOT NULL")
    )
    if sample_fraction < 1.0:
        flights = flights.sample(False, sample_fraction, seed=42)

    airlines = spark.read.csv(f"{data_dir}/airlines.csv", header=True, inferSchema=True)

    airlines_clean = (
        airlines
        .withColumnRenamed("AIRLINE", "AIRLINE_NAME")
        .withColumnRenamed("IATA_CODE", "AIRLINE")
    )

    flights = flights.join(airlines_clean, on="AIRLINE", how="left")

    flights = flights.withColumn(
        "IS_DELAYED", (F.col("ARRIVAL_DELAY") > 15).cast("int")
    )

    flights = flights.withColumn(
        "DEP_HOUR", (F.col("SCHEDULED_DEPARTURE") / 100).cast("int")
    )
    flights = flights.withColumn(
        "DEP_HOUR_SIN", F.sin(F.col("DEP_HOUR") * (2.0 * math.pi / 24))
    ).withColumn(
        "DEP_HOUR_COS", F.cos(F.col("DEP_HOUR") * (2.0 * math.pi / 24))
    )
    flights = flights.withColumn(
        "IS_WEEKEND", (F.col("DAY_OF_WEEK") >= 6).cast("int")
    )
    flights = flights.withColumn(
        "TAXI_OUT_CLEAN",
        F.when(F.col("TAXI_OUT").isNull(), 16.0).otherwise(F.col("TAXI_OUT").cast("double"))
    )
    flights = flights.withColumn(
        "FLIGHT_NUM", F.coalesce(F.col("FLIGHT_NUMBER").cast("double"), F.lit(0.0))
    )
    flights = flights.withColumn(
        "DEP_DELAY_CLEAN",
        F.coalesce(F.col("DEPARTURE_DELAY").cast("double"), F.lit(0.0))
    )

    counts = flights.groupBy("IS_DELAYED").count().collect()
    total  = sum(r["count"] for r in counts)
    weight_map = {r["IS_DELAYED"]: total / (2.0 * r["count"]) for r in counts}
    flights = flights.withColumn(
        "weight",
        F.when(F.col("IS_DELAYED") == 1, float(weight_map.get(1, 1.0)))
         .otherwise(float(weight_map.get(0, 1.0)))
    )

    return flights


NUMERIC_COLS    = ["MONTH", "DAY", "DAY_OF_WEEK",
                   "DEP_HOUR", "DEP_HOUR_SIN", "DEP_HOUR_COS",
                   "IS_WEEKEND", "DISTANCE", "SCHEDULED_TIME",
                   "TAXI_OUT_CLEAN", "FLIGHT_NUM",
                   "DEP_DELAY_CLEAN"]
CATEGORICAL_COLS = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]


def build_features(flights, with_weight: bool = True):
    indexed = flights
    for c in CATEGORICAL_COLS:
        indexed = StringIndexer(
            inputCol=c, outputCol=f"{c}_IDX", handleInvalid="keep"
        ).fit(indexed).transform(indexed)

    feature_cols = NUMERIC_COLS + [f"{c}_IDX" for c in CATEGORICAL_COLS]

    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="features",
        handleInvalid="skip",
    )
    keep_cols = ["features", "IS_DELAYED"]
    if with_weight:
        keep_cols.append("weight")

    final = assembler.transform(indexed).select(
        *keep_cols,
        F.col("IS_DELAYED").alias("label")
    ).drop("IS_DELAYED")

    train, test = final.randomSplit([0.8, 0.2], seed=42)
    return train.cache(), test.cache(), feature_cols


def prepare_data(spark, data_dir: str, sample_fraction: float = 1.0):
    flights = load_and_clean(spark, data_dir, sample_fraction)
    return build_features(flights, with_weight=True)


def prepare_data_scaled(spark, data_dir: str, sample_fraction: float = 1.0):
    flights = load_and_clean(spark, data_dir, sample_fraction)
    train_raw, test_raw, feature_cols = build_features(flights, with_weight=True)

    scaler = StandardScaler(
        inputCol="features", outputCol="scaledFeatures",
        withMean=True, withStd=True
    )
    scaler_model = scaler.fit(train_raw)
    train_scaled = (scaler_model.transform(train_raw)
                                .drop("features")
                                .withColumnRenamed("scaledFeatures", "features"))
    test_scaled  = (scaler_model.transform(test_raw)
                                .drop("features")
                                .withColumnRenamed("scaledFeatures", "features"))
    return train_scaled.cache(), test_scaled.cache(), feature_cols
