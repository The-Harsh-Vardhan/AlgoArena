# AlgoArena

A Streamlit app that compares classical machine learning algorithms on tabular data. Upload a CSV, Excel or JSON file; the app detects classification vs regression, preprocesses the data, trains several scikit-learn models and charts the comparison.

- Live demo: [algo-arena.streamlit.app](https://algo-arena.streamlit.app/)
- Source: [The-Harsh-Vardhan/AlgoArena](https://github.com/The-Harsh-Vardhan/AlgoArena)
- [Architecture](architecture.md)

![Home page](assets/home.png)

## Adult Income results (9 classifiers)

LightGBM and CatBoost lead at 0.8735 accuracy (F1 0.7311 and 0.7320); Naive Bayes is lowest at 0.7984 accuracy. The full table is in the [README](https://github.com/The-Harsh-Vardhan/AlgoArena#results-adult-income-9-classifiers).

## Run it

```bash
git clone https://github.com/The-Harsh-Vardhan/AlgoArena.git
cd AlgoArena
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

Or with Docker: `docker run -p 8501:8501 harshv777/algoarena:latest`
