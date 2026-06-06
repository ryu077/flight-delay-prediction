import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)

from data_preprocessing import get_spark, prepare_data

DATA_DIR        = sys.argv[1] if len(sys.argv) > 1 else "Flight_Dataset"
SAMPLE_FRACTION = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
PLOT_DIR = "plots/gradient_boosted_trees"
os.makedirs(PLOT_DIR, exist_ok=True)


def evaluate(preds):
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
    return auc, acc, f1, pre, rec


def oversample_minority(train_df, ratio: float = 1.0):
    n_pos = train_df.filter("label = 1").count()
    n_neg = train_df.filter("label = 0").count()
    if n_pos >= n_neg * ratio:
        return train_df
    oversample_factor = int((n_neg * ratio) / n_pos)
    minority = train_df.filter("label = 1")
    oversampled = minority
    for _ in range(oversample_factor - 1):
        oversampled = oversampled.union(minority)
    return train_df.filter("label = 0").union(oversampled).sample(
        False, 1.0, seed=42
    )


def main():
    spark = get_spark("GBT - Flight Delay")
    spark.sparkContext.setLogLevel("ERROR")

    print(f">> Loading + preprocessing data  (sample_fraction = {SAMPLE_FRACTION}) ...")
    train_raw, test, feature_cols = prepare_data(spark, DATA_DIR,
                                                 sample_fraction=SAMPLE_FRACTION)

    train_raw = train_raw.drop("weight")
    test      = test.drop("weight")

    print(">> Oversampling minority class (delayed) to balance training set ...")
    train = oversample_minority(train_raw, ratio=0.3).cache()
    print(f"   Balanced train: {train.count():,}    test (unmodified): {test.count():,}")

    print(">> Training GBT (maxIter=30, maxDepth=5, stepSize=0.1) ...")
    gbt = GBTClassifier(
        featuresCol="features",
        labelCol="label",
        maxIter=30,
        maxDepth=5,
        maxBins=700,
        stepSize=0.1,
        featureSubsetStrategy="sqrt",
        seed=42,
    )
    model = gbt.fit(train)
    preds = model.transform(test)
    auc, acc, f1, pre, rec = evaluate(preds)

    print("\n=== Gradient-Boosted Trees results ===")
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
    im = ax.imshow(cm_pd.values, cmap="Oranges")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["On time", "Delayed"])
    ax.set_yticklabels(["On time", "Delayed"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Gradient-Boosted Trees - Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_pd.values[i, j]:,}", ha="center", va="center",
                    color="white" if cm_pd.values[i, j] > cm_pd.values.max()/2 else "black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/confusion_matrix.png", dpi=120)
    plt.close()

    pdf = (preds.select("label", "probability")
                .sample(False, 0.05, seed=42)
                .toPandas())
    pdf["p"] = pdf["probability"].apply(lambda x: float(x[1]))
    pdf = pdf.drop(columns=["probability"])

    thresholds = np.linspace(0, 1, 201)
    tpr, fpr = [], []
    pos = (pdf.label == 1).sum()
    neg = (pdf.label == 0).sum()
    for t in thresholds:
        tp = ((pdf.p >= t) & (pdf.label == 1)).sum()
        fp = ((pdf.p >= t) & (pdf.label == 0)).sum()
        tpr.append(tp / pos if pos else 0)
        fpr.append(fp / neg if neg else 0)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color="#F96167", lw=2, label=f"GBT (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Gradient-Boosted Trees"); plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/roc_curve.png", dpi=120)
    plt.close()

    fi = np.array(model.featureImportances.toArray())
    order = np.argsort(fi)[::-1]
    plt.figure(figsize=(7, 4))
    plt.barh([feature_cols[i] for i in order][::-1],
             [fi[i] for i in order][::-1], color="#028090")
    plt.title("GBT - Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/feature_importance.png", dpi=120)
    plt.close()

    print(">> Sweeping maxIter [10, 20, 30] for convergence plot ...")
    iters_list = [10, 20, 30]
    aucs = []
    for it in iters_list:
        m = GBTClassifier(
            featuresCol="features", labelCol="label",
            maxIter=it, maxDepth=5, maxBins=700,
            stepSize=0.1, featureSubsetStrategy="sqrt", seed=42
        ).fit(train)
        p = m.transform(test)
        a = BinaryClassificationEvaluator(labelCol="label",
                                          metricName="areaUnderROC").evaluate(p)
        aucs.append(a)
        print(f"   maxIter={it}  AUC={a:.4f}")

    plt.figure(figsize=(6, 4))
    plt.plot(iters_list, aucs, "^-", color="#990011", lw=2, markersize=8)
    plt.xlabel("Boosting iterations (maxIter)"); plt.ylabel("AUC on test")
    plt.title("GBT - Boosting Convergence (balanced training)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/iters_vs_auc.png", dpi=120)
    plt.close()

    with open(f"{PLOT_DIR}/metrics.txt", "w") as f:
        f.write(f"AUC={auc:.4f}\nAccuracy={acc:.4f}\nF1={f1:.4f}\n"
                f"Precision={pre:.4f}\nRecall={rec:.4f}\n"
                f"Iter sweep: {list(zip(iters_list, aucs))}\n")

    print(f"\nPlots saved to {PLOT_DIR}/")
    spark.stop()


if __name__ == "__main__":
    main()