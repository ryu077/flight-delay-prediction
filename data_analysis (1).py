from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import matplotlib.pyplot as plt
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")


spark = (SparkSession.builder.appName("FlightDelayEDA").config("spark.driver.memory", "4g").config("spark.sql.shuffle.partitions", "8").config("spark.sql.adaptive.enabled", "true").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

DATA_DIR = "Flight_Dataset"

flights_raw = spark.read.csv(f"{DATA_DIR}/flights.csv",  header=True, inferSchema=True)
airports    = spark.read.csv(f"{DATA_DIR}/airports.csv", header=True, inferSchema=True)
airlines    = spark.read.csv(f"{DATA_DIR}/airlines.csv", header=True, inferSchema=True)


flights = (
    flights_raw
    .filter("CANCELLED = 0 AND DIVERTED = 0")
    .filter("ARRIVAL_DELAY IS NOT NULL")
    .withColumn("IS_DELAYED", (F.col("ARRIVAL_DELAY") > 15).cast("int"))
    .withColumn("DEP_HOUR",   (F.col("SCHEDULED_DEPARTURE") / 100).cast("int"))
)

airline_lookup = (
    airlines
    .withColumnRenamed("AIRLINE", "AIRLINE_NAME")
    .withColumnRenamed("IATA_CODE", "AIRLINE")
)
flights = flights.join(airline_lookup, on="AIRLINE", how="left")

print(f"Loaded {flights.count():,} flights (non-cancelled, non-diverted)")

plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#444466",
    "axes.labelcolor":  "#ccccee",
    "xtick.color":      "#ccccee",
    "ytick.color":      "#ccccee",
    "text.color":       "#e0e0ff",
    "grid.color":       "#2a2a4a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "monospace",
})
PALETTE = ["#7b61ff", "#00d4ff", "#ff6b9d", "#ffd166", "#06ffa5",
           "#ff9f43", "#a29bfe", "#fd79a8", "#55efc4", "#fdcb6e"]

os.makedirs("plots", exist_ok=True)

def save(fig, name):
    path = f"plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   saved -> {path}")


print("\nPlot 1 - Delayed vs On-Time ...")

delay_counts = (
    flights.groupBy("IS_DELAYED")
           .count()
           .toPandas()
)
delay_counts["label"] = delay_counts["IS_DELAYED"].map({0: "On-Time / Early", 1: "Delayed (>15 min)"})

fig, ax = plt.subplots(figsize=(7, 7), facecolor="#0f0f1a")
wedges, texts, autotexts = ax.pie(
    delay_counts["count"],
    labels=delay_counts["label"],
    autopct="%1.1f%%",
    colors=["#06ffa5", "#ff6b9d"],
    startangle=140,
    wedgeprops=dict(width=0.6, edgecolor="#0f0f1a", linewidth=3),
    textprops=dict(color="#e0e0ff", fontsize=13),
)
for at in autotexts:
    at.set_fontsize(14)
    at.set_color("#0f0f1a")
    at.set_fontweight("bold")
ax.set_title("Flight Delay Breakdown", fontsize=18, color="#e0e0ff", pad=20)
save(fig, "plot1_delay_breakdown")


print("Plot 2 - Airline avg delay ...")

airline_delay = (
    flights.groupBy("AIRLINE_NAME")
           .agg(F.avg("ARRIVAL_DELAY").alias("avg_delay"),
                F.count("*").alias("total_flights"))
           .filter("total_flights > 1000")
           .orderBy(F.desc("avg_delay"))
           .toPandas()
)
airline_delay["AIRLINE_NAME"] = airline_delay["AIRLINE_NAME"].str.replace(
    r"\s*(Inc\.|Co\.|LLC|Ltd\.?|Airlines?|Air Lines?)", "", regex=True).str.strip()

fig, ax = plt.subplots(figsize=(12, 6), facecolor="#0f0f1a")
bars = ax.barh(airline_delay["AIRLINE_NAME"], airline_delay["avg_delay"],
               color=PALETTE[:len(airline_delay)], edgecolor="#0f0f1a", linewidth=0.5)
ax.axvline(0, color="#ccccee", linewidth=0.8, linestyle="--")
ax.set_xlabel("Average Arrival Delay (minutes)")
ax.set_title("Average Arrival Delay by Airline", fontsize=16, color="#e0e0ff", pad=15)
ax.invert_yaxis()
ax.grid(axis="x")
for bar, val in zip(bars, airline_delay["avg_delay"]):
    ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
            f"{val:.1f} min", va="center", fontsize=9, color="#e0e0ff")
fig.tight_layout()
save(fig, "plot2_airline_delay")


print("Plot 3 - Monthly trend ...")

monthly = (
    flights.groupBy("MONTH")
           .agg(F.avg("ARRIVAL_DELAY").alias("avg_delay"),
                F.avg("IS_DELAYED").alias("delay_rate"))
           .orderBy("MONTH")
           .toPandas()
)
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
monthly["month_name"] = monthly["MONTH"].apply(lambda x: month_names[x-1])

fig, ax1 = plt.subplots(figsize=(12, 5), facecolor="#0f0f1a")
ax2 = ax1.twinx()
ax1.plot(monthly["month_name"], monthly["avg_delay"], color="#7b61ff",
         marker="o", linewidth=2.5, markersize=8, label="Avg Delay (min)")
ax1.fill_between(monthly["month_name"], monthly["avg_delay"], alpha=0.15, color="#7b61ff")
ax2.bar(monthly["month_name"], monthly["delay_rate"]*100,
        color="#ffd166", alpha=0.4, label="Delay Rate (%)")
ax1.set_ylabel("Average Delay (minutes)", color="#7b61ff")
ax2.set_ylabel("Delay Rate (%)", color="#ffd166")
ax1.set_title("Monthly Flight Delay Trend", fontsize=16, color="#e0e0ff", pad=15)
ax1.tick_params(axis="y", colors="#7b61ff")
ax2.tick_params(axis="y", colors="#ffd166")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc="upper left",
           facecolor="#1a1a2e", edgecolor="#444466", labelcolor="#e0e0ff")
ax1.grid(axis="y")
fig.tight_layout()
save(fig, "plot3_monthly_trend")


print("Plot 8 - Top 10 delayed airports ...")

airport_delay = (
    flights.groupBy("ORIGIN_AIRPORT")
           .agg(F.avg("ARRIVAL_DELAY").alias("avg_delay"),
                F.count("*").alias("total_flights"))
           .filter("total_flights > 500")
           .join(airports.withColumnRenamed("IATA_CODE", "ORIGIN_AIRPORT"),
                 on="ORIGIN_AIRPORT", how="left")
           .select("ORIGIN_AIRPORT", "CITY", "STATE", "avg_delay", "total_flights")
           .orderBy(F.desc("avg_delay"))
           .limit(10)
           .toPandas()
)
airport_delay["label"] = airport_delay["ORIGIN_AIRPORT"] + "\n" + \
                          airport_delay["CITY"].fillna("")

fig, ax = plt.subplots(figsize=(12, 6), facecolor="#0f0f1a")
bars = ax.bar(airport_delay["label"], airport_delay["avg_delay"],
              color=PALETTE[:10], edgecolor="#0f0f1a", linewidth=0.5, width=0.6)
ax.set_ylabel("Average Arrival Delay (min)")
ax.set_title("Top 10 Most Delayed Departure Airports", fontsize=16, color="#e0e0ff", pad=15)
ax.grid(axis="y")
for bar, val in zip(bars, airport_delay["avg_delay"]):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.3,
            f"{val:.1f}", ha="center", fontsize=9, color="#e0e0ff")
fig.tight_layout()
save(fig, "plot8_top_delayed_airports")


print("Plot 9 - Cancellation reasons ...")

cancel = (
    flights_raw.filter("CANCELLED = 1")
               .groupBy("CANCELLATION_REASON")
               .count()
               .toPandas()
)
reason_map = {"A": "Airline/Carrier", "B": "Weather",
              "C": "NAS (Air Traffic)", "D": "Security"}
cancel["reason"] = cancel["CANCELLATION_REASON"].map(reason_map).fillna("Unknown")
cancel = cancel.sort_values("count", ascending=False)

fig, ax = plt.subplots(figsize=(8, 5), facecolor="#0f0f1a")
bars = ax.bar(cancel["reason"], cancel["count"],
              color=["#ff6b9d","#ffd166","#00d4ff","#06ffa5"][:len(cancel)],
              edgecolor="#0f0f1a", linewidth=0.5, width=0.5)
ax.set_ylabel("Number of Cancellations")
ax.set_title("Flight Cancellation Reasons", fontsize=16, color="#e0e0ff", pad=15)
ax.grid(axis="y")
for bar, val in zip(bars, cancel["count"]):
    ax.text(bar.get_x() + bar.get_width()/2, val + 50,
            f"{val:,}", ha="center", fontsize=10, color="#e0e0ff")
fig.tight_layout()
save(fig, "plot9_cancellation_reasons")


print("Plot 11 - Busiest routes ...")

routes = (
    flights.withColumn("route", F.concat_ws(" -> ", F.col("ORIGIN_AIRPORT"),
                                              F.col("DESTINATION_AIRPORT")))
           .groupBy("route")
           .agg(F.count("*").alias("total_flights"),
                F.avg("ARRIVAL_DELAY").alias("avg_delay"))
           .orderBy(F.desc("total_flights"))
           .limit(10)
           .toPandas()
)

fig, ax = plt.subplots(figsize=(12, 6), facecolor="#0f0f1a")
scatter = ax.scatter(routes["total_flights"], routes["avg_delay"],
                     c=PALETTE[:10], s=200, zorder=5, edgecolors="#0f0f1a", linewidth=1.5)
for _, row in routes.iterrows():
    ax.annotate(row["route"],
                xy=(row["total_flights"], row["avg_delay"]),
                xytext=(8, 4), textcoords="offset points",
                fontsize=8, color="#e0e0ff")
ax.set_xlabel("Total Flights")
ax.set_ylabel("Average Arrival Delay (min)")
ax.set_title("Top 10 Busiest Routes - Volume vs Delay", fontsize=16, color="#e0e0ff", pad=15)
ax.grid()
fig.tight_layout()
save(fig, "plot11_busiest_routes")


print("\nAll 6 plots saved successfully!")
print("   Files: plots/plot1_delay_breakdown.png, plot2_airline_delay.png,")
print("          plot3_monthly_trend.png, plot8_top_delayed_airports.png,")
print("          plot9_cancellation_reasons.png, plot11_busiest_routes.png")

spark.stop()