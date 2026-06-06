import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)

from data_preprocessing import get_spark, prepare_data_scaled

DATA_DIR        = sys.argv[1] if len(sys.argv) > 1 else "Flight_Dataset"
SAMPLE_FRACTION = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
PLOT_DIR = "plots/logistic_regression"
os.makedirs(PLOT_DIR, exist_ok=True)


def main():
    spark = get_spark("LogisticRegression - Flight Delay")
    spark.sparkContext.setLogLevel("ERROR")

    print(f">> Loading + preprocessing data  (sample_fraction = {SAMPLE_FRACTION}) ...")
    train, test, feature_cols = prepare_data_scaled(
        spark, DATA_DIR, sample_fraction=SAMPLE_FRACTION
    )
    print(f"   train: {train.count():,}    test: {test.count():,}")

    print(">> Training Logistic Regression (maxIter=100, regParam=0.001, weighted) ...")
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        weightCol="weight",
        maxIter=100,
        regParam=0.001,
        elasticNetParam=0.0,
        standardization=False,
        threshold=0.45,
    )
    model = lr.fit(train)
    preds = model.transform(test)

    auc = BinaryClassificationEvaluator(labelCol="label",
                                        metricName="areaUnderROC").evaluate(preds)
    acc = MulticlassClassificationEvaluator(labelCol="label",
                                            metricName="accuracy").evaluate(preds)
    f1  = MulticlassClassificationEvaluator(labelCol="label",
                                            metricName="f1").evaluate(preds)
    pre = MulticlassClassificationEvaluator(labelCol="label",
                                            metricName="weightedPrecision").evaluate(preds)
    rec = MulticlassClassificationEvaluator(labelCol="label",
                                            metricName="weightedRecall").evaluate(preds)

    print("\n=== Logistic Regression results ===")
    print(f"AUC      : {auc:.4f}")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1       : {f1:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall   : {rec:.4f}")

    cm_pd = (preds.groupBy("label", "prediction").count().toPandas()
              .pivot(index="label", columns="prediction", values="count")
              .fillna(0).astype(int))
    for col in [0, 1]:
        if col not in cm_pd.columns:
            cm_pd[col] = 0
    for idx in [0, 1]:
        if idx not in cm_pd.index:
            cm_pd.loc[idx] = 0
    cm_pd = cm_pd.sort_index().sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_pd.values, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["On time", "Delayed"])
    ax.set_yticklabels(["On time", "Delayed"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Logistic Regression - Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_pd.values[i, j]:,}", ha="center", va="center",
                    color="white" if cm_pd.values[i, j] > cm_pd.values.max()/2 else "black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/confusion_matrix.png", dpi=120)
    plt.close()

    roc = model.summary.roc.toPandas()
    plt.figure(figsize=(5, 4))
    plt.plot(roc["FPR"], roc["TPR"], color="#1E2761", lw=2,
             label=f"Logistic Regression (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Logistic Regression"); plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/roc_curve.png", dpi=120)
    plt.close()

    coefs = np.array(model.coefficients.toArray())
    order = np.argsort(np.abs(coefs))[::-1]
    plt.figure(figsize=(7, 4))
    plt.barh([feature_cols[i] for i in order][::-1],
             [coefs[i] for i in order][::-1],
             color=["#F96167" if coefs[i] > 0 else "#2F3C7E" for i in order][::-1])
    plt.title("Logistic Regression - Feature Coefficients")
    plt.xlabel("Coefficient (positive => pushes toward 'delayed')")
    plt.axvline(0, color="black", lw=0.6)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/coefficients.png", dpi=120)
    plt.close()

    probs = (preds.select("label", "probability")
                  .sample(False, 0.05, seed=42)
                  .toPandas())
    probs["p_delay"] = probs["probability"].apply(lambda x: float(x[1]))
    probs = probs.drop(columns=["probability"])

    plt.figure(figsize=(6, 4))
    plt.hist(probs.loc[probs.label == 0, "p_delay"], bins=40,
             alpha=0.6, label="Actual on-time", color="#69A297")
    plt.hist(probs.loc[probs.label == 1, "p_delay"], bins=40,
             alpha=0.6, label="Actual delayed", color="#B85042")
    plt.axvline(0.45, color="black", lw=1.2, linestyle="--", label="threshold=0.45")
    plt.xlabel("Predicted P(delay)"); plt.ylabel("Number of flights")
    plt.title("Predicted Probability Distribution"); plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/probability_hist.png", dpi=120)
    plt.close()

    with open(f"{PLOT_DIR}/metrics.txt", "w") as f:
        f.write(f"AUC={auc:.4f}\nAccuracy={acc:.4f}\nF1={f1:.4f}\n"
                f"Precision={pre:.4f}\nRecall={rec:.4f}\n")

    print(f"\nPlots saved to {PLOT_DIR}/")
    spark.stop()


if __name__ == "__main__":
    main()