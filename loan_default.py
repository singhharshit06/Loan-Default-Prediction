"""Loan Default Prediction System - Major Project (Data Science)
Author: Harshit Kumar Singh
Run from this folder:  python loan_default.py
"""
import base64, sqlite3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def save(name):
    plt.tight_layout(); plt.savefig(f"outputs/{name}.png", dpi=130); plt.close()

# 1. Load data. In the file credit_risk: 1 = good, 0 = bad, so default = 1 - credit_risk
df = pd.read_csv("data/german_credit.csv")
df["default"] = 1 - df["credit_risk"]
print("Shape:", df.shape, "| Missing:", df.isnull().sum().sum(), "| Default rate:", df["default"].mean())

# 2. SQL analysis using SQLite
con = sqlite3.connect("data/loans.db")
df.to_sql("loans", con, if_exists="replace", index=False)
queries = [q.strip() for q in open("queries.sql").read().split(";") if q.strip()]
tables = [pd.read_sql(q, con) for q in queries]
con.close()
for t in tables: print(t.to_string(index=False), "\n")

# 3. Exploratory data analysis
sns.countplot(data=df, x="default"); plt.title("Loans: 0 = repaid, 1 = default"); save("1_default_count")
sns.boxplot(data=df, x="default", y="duration"); plt.title("Loan duration (months)"); save("2_duration")
sns.boxplot(data=df, x="default", y="amount"); plt.title("Loan amount (DM)"); save("3_amount")
df.groupby("status")["default"].mean().sort_values().plot.barh(figsize=(8, 4))
plt.title("Default rate by checking account status"); save("4_status")

# 4. Features. Sex/marital status and foreign worker are left out for fairness
X = df.drop(columns=["credit_risk", "default", "personal_status_sex", "foreign_worker"])
y = df["default"]
numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
prep = ColumnTransformer([("num", StandardScaler(), numeric),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])

# 5. Train two models; choose using cross-validation on training data only
models = {"Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
          "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                  min_samples_leaf=3, random_state=42)}
rows, fitted = [], {}
for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train); fitted[name] = pipe
    pred, prob = pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]
    rows.append({"Model": name, "CV ROC AUC": cv, "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred), "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred), "ROC AUC": roc_auc_score(y_test, prob)})
results = pd.DataFrame(rows).round(3)
results.to_csv("outputs/metrics.csv", index=False)
best = results.sort_values("CV ROC AUC").iloc[-1]["Model"]
print(results.to_string(index=False), "\nSelected model:", best)
ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test, cmap="Blues")
plt.title(f"Confusion matrix - {best}"); save("5_confusion_matrix")
ax = plt.gca()
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=ax, name=name)
plt.title("ROC curves"); save("6_roc_curve")

# 6. Dashboard: one HTML file that opens in any browser
def img(n):
    data = base64.b64encode(open(f"outputs/{n}.png", "rb").read()).decode()
    return f'<img src="data:image/png;base64,{data}">'
cards = "".join(f"<div><b>{v}</b><br>{k}</div>" for k, v in
                [("Total loans", len(df)), ("Defaults", int(y.sum())),
                 ("Default rate", f"{y.mean():.0%}"), ("Selected model", best)])
charts = "".join(img(n) for n in ["1_default_count", "2_duration", "3_amount", "4_status",
                                  "5_confusion_matrix", "6_roc_curve"])
html = f"""<!DOCTYPE html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Loan Default Dashboard</title><style>
body{{font-family:Arial;background:#f2f5f9;margin:20px;color:#0B2545}} img{{max-width:100%;background:#fff}}
.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin:12px 0}}
.c div{{background:#0B2545;color:#fff;padding:14px}} table{{border-collapse:collapse;background:#fff}}
td,th{{padding:6px 12px;border:1px solid #ccc}}</style>
<h1>Loan Default Dashboard</h1><div class="g c">{cards}</div><div class="g">{charts}</div>
<h2>Model comparison</h2>{results.to_html(index=False)}"""
open("dashboard.html", "w").write(html)
