# Steel TCM — прогноз аномалий холодной прокатки

## О проекте
На открытом датасете TCM (Tandem Cold Mill) обучается классификатор Random Forest,
распознающий аномалии процесса (подшипник, двигатель, валки и т.д.).
Интерфейс прогноза — Streamlit.

## Датасет
TCM: Benchmark Datasets for Predictive Maintenance in Steel Manufacturing
Источник: Zenodo / AGH University of Krakow
Ссылка: https://zenodo.org/records/11469702
Объём ~20 000 примеров, 51 признак, доля аномалий ~5%.

## Быстрый старт
```bash
pip install -r requirements.txt
python data/download_data.py
python src/train.py
streamlit run app/streamlit_app.py