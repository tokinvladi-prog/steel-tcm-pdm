import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = os.path.join("models", "model.pkl")

st.set_page_config(page_title="Steel TCM", layout="wide")
st.title("Прогноз аномалий холодной прокатки (TCM)")
st.caption("Классическое ML · Random Forest · открытый датасет TCM")

@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]

if not os.path.exists(MODEL_PATH):
    st.error("Файл модели не найден. Сначала выполните: python src/train.py")
    st.stop()

model, features = load_model()

tab1, tab2 = st.tabs(["Обзор данных", "Прогноз"])

with tab1:
    st.subheader("Обзор датасета")
    data_path = os.path.join("data", "tcm5_dataset_1.csv")
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        st.write(f"Примеров: {len(df)}, признаков: {df.shape[1]}")
        st.dataframe(df.head(20))
        numeric_cols = df.select_dtypes("number").columns[:10]
        st.bar_chart(df[numeric_cols].mean())
    else:
        st.info("Файл данных не найден. Запустите download_data.py.")

with tab2:
    st.subheader("Введите технологические параметры")
    key_features = features[:8]
    input_values = {}
    cols = st.columns(4)
    for i, feat in enumerate(key_features):
        with cols[i % 4]:
            input_values[feat] = st.number_input(feat, value=0.0, format="%.4f")

    if st.button("Спрогнозировать", type="primary"):
        row = {f: 0.0 for f in features}
        row.update(input_values)
        X_input = pd.DataFrame([row])[features]
        pred = model.predict(X_input)[0]
        prob = model.predict_proba(X_input)[0][1]
        if pred == 1:
            st.error(f"Прогноз: есть риск аномалии (вероятность {prob:.2%})")
        else:
            st.success(f"Прогноз: норма (вероятность аномалии {prob:.2%})")