# Plant Growth Milestone Predictor

Streamlit application based on the uploaded Colab notebook.

## Files
- `app.py`: interactive prediction app and model evaluation.
- `requirements.txt`: Python dependencies.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
1. Create a GitHub repository.
2. Upload `app.py` and `requirements.txt`.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Create app, choose this repository, branch `main`, main file `app.py`.
5. Deploy.

## Data source
The notebook reads a Google Sheets CSV export using its spreadsheet ID and GID.
The spreadsheet must be accessible to the deployed app (share it as Viewer to anyone with the link, if permitted by your project owner).

## Notes
The app cleans duplicate rows and missing values, then trains Logistic Regression, Decision Tree (max_depth=3), and Gaussian Naive Bayes models. It uses a preprocessing pipeline with standard scaling for numeric columns and one-hot encoding for categorical columns. This makes categorical inputs suitable for a web form and avoids fitting preprocessing on the full dataset before the train/test split.
