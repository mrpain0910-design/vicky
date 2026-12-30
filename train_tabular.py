import os
import joblib
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

os.makedirs("models", exist_ok=True)

# 1. Diabetes (built-in real dataset)
diab = load_diabetes(as_frame=True)
X_d = diab.data
y_d = (diab.target >= 140).astype(int)
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_d, y_d, test_size=0.2, random_state=42)
diab_model = RandomForestClassifier(n_estimators=150, random_state=42).fit(Xd_tr, yd_tr)
print(f"Diabetes Accuracy: {accuracy_score(yd_te, diab_model.predict(Xd_te)):.2%}")
joblib.dump(diab_model, "models/diabetes_model.pkl")

# 2. Heart Disease (data/heart.csv)
if os.path.exists("data/heart.csv"):
    hdf = pd.read_csv("data/heart.csv").dropna()
    target = "target" if "target" in hdf.columns else hdf.columns[-1]
    X_h = pd.get_dummies(hdf.drop(columns=[target]), drop_first=True)
    y_h = hdf[target]
    Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(X_h, y_h, test_size=0.2, random_state=42)
    heart_model = RandomForestClassifier(n_estimators=150, random_state=42).fit(Xh_tr, yh_tr)
    print(f"Heart Disease Accuracy: {accuracy_score(yh_te, heart_model.predict(Xh_te)):.2%}")
    joblib.dump({"model": heart_model, "features": list(X_h.columns)}, "models/heart_model.pkl")
else:
    print("data/heart.csv not found — check filename.")

# 3. Chronic Kidney Disease (data/kidney.csv)
if os.path.exists("data/kidney.csv"):
    kdf = pd.read_csv("data/kidney.csv")
    if "id" in kdf.columns:
        kdf = kdf.drop(columns=["id"])
    # Clean whitespace/tabs commonly found in CKD CSV
    for col in kdf.select_dtypes(include="object").columns:
        kdf[col] = kdf[col].astype(str).str.strip()
    target = "classification" if "classification" in kdf.columns else kdf.columns[-1]
    kdf = kdf[kdf[target].isin(["ckd", "notckd", "0", "1"])]
    X_k = kdf.drop(columns=[target]).apply(pd.to_numeric, errors="coerce")
    X_k = X_k.fillna(X_k.median())
    y_k = kdf[target].map(lambda v: 1 if str(v).lower() in ["ckd", "1"] else 0)
    Xk_tr, Xk_te, yk_tr, yk_te = train_test_split(X_k, y_k, test_size=0.2, random_state=42)
    kidney_model = RandomForestClassifier(n_estimators=150, random_state=42).fit(Xk_tr, yk_tr)
    print(f"Chronic Kidney Disease Accuracy: {accuracy_score(yk_te, kidney_model.predict(Xk_te)):.2%}")
    joblib.dump({"model": kidney_model, "features": list(X_k.columns)}, "models/kidney_model.pkl")
else:
    print("data/kidney.csv not found — check filename.")