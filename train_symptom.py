import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

os.makedirs("models", exist_ok=True)

symptom_data = [
    ("frequent urination excessive thirst fatigue blurred vision weight loss", "Diabetes"),
    ("high blood sugar slow healing wounds tingling hands feet dry mouth", "Diabetes"),
    ("increased hunger tired weak numbness in feet frequent peeing", "Diabetes"),
    ("chest pain shortness of breath dizziness left arm pain sweating", "Heart Disease"),
    ("irregular heartbeat palpitations fatigue swelling ankles tight chest", "Heart Disease"),
    ("chest pressure pain radiating to jaw nausea breathlessness", "Heart Disease"),
    ("swelling legs ankles foamy urine fatigue nausea shortness of breath", "Kidney Disease"),
    ("reduced urination flank pain high blood pressure itchy skin puffy eyes", "Kidney Disease"),
    ("blood in urine lower back pain weakness swollen feet loss of appetite", "Kidney Disease"),
    ("yellowing skin eyes dark urine abdominal pain nausea fatigue", "Liver Disease"),
    ("loss of appetite swollen abdomen easy bruising jaundice itchy skin", "Liver Disease"),
    ("pale stool stomach pain upper right abdomen yellow eyes vomiting", "Liver Disease"),
]

X_sym, y_sym = zip(*symptom_data)

sym_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
])
sym_pipeline.fit(X_sym, y_sym)

joblib.dump(sym_pipeline, "models/symptom_model.pkl")
print("Saved models/symptom_model.pkl successfully!")