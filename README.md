# PlantVision AI — Plant Growth Milestone Predictor

Five-page Streamlit dashboard based on the uploaded Colab notebook.

## Pages
1. Home Dashboard
2. Plant Prediction
3. Model Evaluation
4. Dataset Explorer
5. About Project

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Upload `app.py`, `requirements.txt`, and `README.md` to a GitHub repository. In Streamlit Community Cloud, create an app using branch `main` and main file `app.py`.

## Data
Uses the same Google Sheets CSV export referenced in the notebook. The sheet must be accessible to the deployed app.

## Modeling
Uses the notebook's feature names and categorical mappings, stratified 80/20 split with random_state=42, Logistic Regression and Gaussian Naive Bayes with StandardScaler pipelines, and Decision Tree with max_depth=3. Evaluation metrics are calculated on the same held-out test split.
