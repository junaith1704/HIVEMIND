import pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier

MODEL_PATH = r"C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_models\model.pkl"

original = pd.read_csv(r"C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_data\heart_disease.csv")
new_data = pd.read_csv(r"C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_data\new_data.csv")
new_data = new_data.dropna()

df = pd.concat([original, new_data], ignore_index=True)
df = df.dropna()
df["target"] = df["target"].astype(int)

feature_cols = ["age","sex","cp","trestbps","chol","fbs","restecg",
                "thalach","exang","oldpeak","slope","ca","thal"]

X = df[feature_cols]
y = df["target"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

joblib.dump(model, MODEL_PATH)
print("Retrained and saved.")