"""Train the loan-default model (simple version).

Input:  loan_features.csv   (from build_loan_features.py)
Output: models/loan_model.pkl, models/loan_metrics.json
Run:    python train_loan_model.py
"""
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------- 1. Load the data ----------
df = pd.read_csv("loan_features.csv")
print("Loans:", len(df), "| bad loans:", df["bad"].sum(), f"({df['bad'].mean():.1%})")

features = [
    "amount", "duration", "payments", "account_age_days", "has_card", "client_age",
    "avg_salary", "unemployment_95", "population", "urban_ratio", "entrepreneurs_per_1000",
    "crime_rate_95", "n_trans_6m", "avg_balance_6m", "min_balance_6m", "credits_6m",
    "withdrawals_6m", "n_negative_balance_6m", "balance_before_loan",
    "monthly_credits", "monthly_withdrawals", "payment_to_income", "payment_to_salary",
    "frequency", "gender",
]
X = df[features]
y = df["bad"]

# turn the two text columns (frequency, gender) into 0/1 columns
X = pd.get_dummies(X, columns=["frequency", "gender"], drop_first=True, dtype=int)

# ---------- 2. Split into train and test ----------
# stratify keeps the same share of bad loans in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# fill missing values with the median of the TRAIN data
medians = X_train.median()
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

print("Train loans:", len(X_train), "| test loans:", len(X_test), "\n")

# ---------- 3. Logistic regression ----------
log_model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
log_model.fit(X_train, y_train)
log_prob = log_model.predict_proba(X_test)[:, 1]
log_auc = roc_auc_score(y_test, log_prob)
log_ap = average_precision_score(y_test, log_prob)
print(f"Logistic regression  ROC-AUC {log_auc:.3f}   avg precision {log_ap:.3f}")

# ---------- 4. Random forest ----------
rf_model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                  class_weight="balanced_subsample", random_state=42)
rf_model.fit(X_train, y_train)
rf_prob = rf_model.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_prob)
rf_ap = average_precision_score(y_test, rf_prob)
print(f"Random forest        ROC-AUC {rf_auc:.3f}   avg precision {rf_ap:.3f}")

# ---------- 5. Gradient boosting ----------
gb_model = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                      subsample=0.8, random_state=42)
gb_model.fit(X_train, y_train)
gb_prob = gb_model.predict_proba(X_test)[:, 1]
gb_auc = roc_auc_score(y_test, gb_prob)
gb_ap = average_precision_score(y_test, gb_prob)
print(f"Gradient boosting    ROC-AUC {gb_auc:.3f}   avg precision {gb_ap:.3f}")

# ---------- 6. Pick the best model (highest ROC-AUC) ----------
if rf_auc >= log_auc and rf_auc >= gb_auc:
    best_name, best_model, best_auc, best_ap, best_prob = "Random forest", rf_model, rf_auc, rf_ap, rf_prob
elif gb_auc >= log_auc:
    best_name, best_model, best_auc, best_ap, best_prob = "Gradient boosting", gb_model, gb_auc, gb_ap, gb_prob
else:
    best_name, best_model, best_auc, best_ap, best_prob = "Logistic regression", log_model, log_auc, log_ap, log_prob
print("\nBest model:", best_name)

# ---------- 7. Risk levels (checked on the test loans) ----------
low_limit = 0.15    # below this score = Low risk
high_limit = 0.40   # at or above this score = High risk

low = y_test[best_prob < low_limit]
medium = y_test[(best_prob >= low_limit) & (best_prob < high_limit)]
high = y_test[best_prob >= high_limit]
print("\nActual bad-loan rate on the test loans:")
print(f"  Low risk    ({len(low):>3} loans): {low.mean():.1%}")
print(f"  Medium risk ({len(medium):>3} loans): {medium.mean():.1%}")
print(f"  High risk   ({len(high):>3} loans): {high.mean():.1%}")

# ---------- 8. What matters most (from the random forest) ----------
importance = pd.Series(rf_model.feature_importances_, index=X.columns)
print("\nMost important features (random forest):")
print(importance.sort_values(ascending=False).head(10).round(3).to_string())

# ---------- 9. Save ----------
os.makedirs("models", exist_ok=True)
joblib.dump({"model": best_model, "columns": list(X.columns), "medians": medians},
            "models/loan_model.pkl")

metrics = {
    "model": best_name,
    "roc_auc": round(best_auc, 3),
    "avg_precision": round(best_ap, 3),
    "bad_loan_rate": round(float(y.mean()), 3),
    "test_loans": len(y_test),
    "test_bad_loans": int(y_test.sum()),
    "low_limit": low_limit,
    "high_limit": high_limit,
    "tiers": {
        "Low": {"loans": len(low), "bad_rate": round(float(low.mean()), 3) if len(low) else None},
        "Medium": {"loans": len(medium), "bad_rate": round(float(medium.mean()), 3) if len(medium) else None},
        "High": {"loans": len(high), "bad_rate": round(float(high.mean()), 3) if len(high) else None},
    },
    "top_features": importance.sort_values(ascending=False).head(10).round(3).to_dict(),
}
with open("models/loan_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nSaved models/loan_model.pkl and models/loan_metrics.json")
