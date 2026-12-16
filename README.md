# PlantVision AI — Plant Growth Milestone Predictor

## Pages
- Home Dashboard
- Plant Prediction
- Prediction History
- Model Evaluation
- Dataset Explorer
- About Project

## Prediction features
- Care prompts compared with dataset medians (not professional agronomic advice).
- Session-based prediction history, up to 100 entries.
- PDF report for the latest prediction.
- Input-vs-dataset-median visualization.

History is stored in Streamlit session state and is not permanent across session resets.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy by uploading `app.py`, `requirements.txt`, and this README to GitHub and allowing Streamlit Community Cloud to redeploy.
