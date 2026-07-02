# Flight Delay Prediction with PySpark + Spark MLlib

Big Data Analytics team project — 4-member version where each member owns one
classification model.

| File | Member | Model |
|------|--------|-------|
| `model_logistic_regression.py`     | Member 1 | Logistic Regression |
| `model_decision_tree.py`           | Member 2 | Decision Tree |
| `model_random_forest.py`           | Member 3 | Random Forest |
| `model_gradient_boosted_trees.py`  | Member 4 | Gradient-Boosted Trees |
| `data_preprocessing.py`            | shared   | data loading + feature engineering |
| `Flight_Delay_Prediction.ipynb`    | combined | full notebook (EDA + all four models) |

Dataset: [2015 Flight Delays and Cancellations (Kaggle)](https://www.kaggle.com/datasets/usdot/flight-delays) — already in `Flight_Dataset/`.

---

## 1. One-time setup on Kali Linux

You said Spark is already installed on the Kali VM. Make sure these env vars are exported (add to `~/.bashrc` so every shell sees them):

```bash
export SPARK_HOME=/opt/spark               # adjust to your install path
export PATH=$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH
export PYSPARK_PYTHON=python3
```

Install the Python libraries the model scripts need:

```bash
pip3 install pyspark numpy pandas matplotlib jupyter
```

(If `pip3` complains about an externally-managed environment on Kali, use a venv:
`python3 -m venv ~/spark-env && source ~/spark-env/bin/activate && pip install ...`.)

---

## 2. Project layout

```
big_data_project/
├── Flight_Dataset/
│   ├── flights.csv       (~580 MB, 5.8 M rows)
│   ├── airlines.csv
│   └── airports.csv
├── data_preprocessing.py
├── model_logistic_regression.py        ← Member 1
├── model_decision_tree.py              ← Member 2
├── model_random_forest.py              ← Member 3
├── model_gradient_boosted_trees.py     ← Member 4
├── Flight_Delay_Prediction.ipynb       ← full notebook
├── plots/                              ← created at runtime
└── README.md
```

`cd` into `big_data_project/` before running anything below.

---

## 3. Run the four models with `spark-submit`

Each script is self-contained — it builds its own SparkSession, trains its
model on the **full 5.8 M-row dataset** (Spark distributes the work across all
CPU cores), prints metrics and writes its plots into `plots/<model_name>/`.

```bash
# Member 1 — Logistic Regression  (full dataset)
spark-submit \
    --master local[*] \
    --driver-memory 4g \
    model_logistic_regression.py Flight_Dataset

# Member 2 — Decision Tree
spark-submit --master local[*] --driver-memory 4g \
    model_decision_tree.py Flight_Dataset

# Member 3 — Random Forest
spark-submit --master local[*] --driver-memory 4g \
    model_random_forest.py Flight_Dataset

# Member 4 — Gradient-Boosted Trees
spark-submit --master local[*] --driver-memory 4g \
    model_gradient_boosted_trees.py Flight_Dataset
```

`local[*]` tells Spark to use all CPU cores on the VM. The first positional
argument is the folder containing the three CSVs.

### Optional second argument — sample fraction

If your VM is RAM-tight or you just want a quick sanity check, pass a sample
fraction between 0 and 1 as the **second** argument:

```bash
# 20 % sample - finishes in 2-3 min on a 4 GB VM
spark-submit --master local[*] --driver-memory 4g \
    model_random_forest.py Flight_Dataset 0.2
```

The script always trains on every row that survives the filter; the only
sub-sampling that ever happens is when collecting predictions to the driver
for plotting (5 % so the matplotlib charts render quickly).

After every script you'll find:

```
plots/<model>/confusion_matrix.png
plots/<model>/roc_curve.png
plots/<model>/feature_importance.png   (or coefficients.png for LR)
plots/<model>/<tuning>_vs_auc.png
plots/<model>/metrics.txt
```

---

## 4. Run the unified notebook

```bash
jupyter notebook Flight_Delay_Prediction.ipynb
```

The notebook contains EDA, all four models and a final side-by-side comparison
(combined ROC curves and a bar chart of AUC / Accuracy / F1 / Precision / Recall).

> The notebook now defaults to `SAMPLE = 1.0` (the full 5.8 M rows) — that's
> the proper big-data run. If your VM only has 4 GB and you need a quick
> sanity check, drop `SAMPLE` to `0.2` at the top of section 4.

---

## 5. Speed / memory tips for the VM

* `flights.csv` is 580 MB on disk and ~2 GB once Spark expands it in memory.
  Allocate **at least 6 GB RAM** to the VM and use `--driver-memory 4g` (or
  `6g` if a job OOMs).
* Spark splits the dataset into partitions and processes them in parallel
  across CPU cores — `local[*]` uses every core you've given the VM. Add
  more vCPUs in the VirtualBox settings for a real speed bump.
* If a job is taking too long, run with the optional sample fraction
  (`... model_random_forest.py Flight_Dataset 0.2`) to iterate faster, then
  do one final full-dataset run for your report.
* Spark prints a lot of `INFO` lines; the scripts call
  `setLogLevel("ERROR")` to keep output readable.

---

## 6. What each member can present

* **Member 1 (LR):** linear baseline, coefficient interpretation, ROC, probability histogram.
* **Member 2 (DT):** non-linear splits, feature importance, depth-vs-AUC tuning curve.
* **Member 3 (RF):** ensemble bagging, feature importance, numTrees-vs-AUC convergence.
* **Member 4 (GBT):** boosting, feature importance, iterations-vs-AUC convergence and best overall AUC.

The presentation (`Flight_Delay_Prediction.pptx`) walks through the project in
the same order and has one section per member .
