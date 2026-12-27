import joblib
import pandas as pd

MODEL_PATH = "models/model.pkl"

def predict(row: dict):
    bundle = joblib.load(MODEL_PATH)
    model, features = bundle["model"], bundle["features"]
    X = pd.DataFrame([row])[features]
    return model.predict(X)[0], model.predict_proba(X)[0][1]

if __name__ == "__main__":
    print("Используйте predict(row) из своего кода.")