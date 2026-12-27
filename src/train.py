import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

DATA_PATH = os.path.join("data", "tcm5_dataset_1.csv")
MODEL_PATH = os.path.join("models", "model.pkl")


def load_data():
    df = pd.read_csv(DATA_PATH)
    label_cols = [c for c in df.columns if "Anomaly" in c or "anomaly" in c]
    label_col = label_cols[0] if label_cols else df.columns[-1]
    y = df[label_col].astype(int)
    X = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    return X, y, label_col


def main():
    X, y, label_col = load_data()
    print(f"Признаков: {X.shape[1]}, примеров: {len(y)}")
    print(f"Метка: {label_col}, доля аномалий: {y.mean():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": model, "features": list(X.columns)}, MODEL_PATH)
    print(f"\nМодель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
