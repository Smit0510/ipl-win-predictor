# IPL Win Predictor

Two Streamlit apps that use XGBoost to predict IPL match outcomes.

| App | When to use | Notebook |
|---|---|---|
| `IPL_app.py` | During a run chase | [chase_model.ipynb](chase_model.ipynb) |
| `pre_IPL_app.py` | Before the match | [pre_match_model.ipynb](pre_match_model.ipynb) |

## Run locally
```bash
git clone https://github.com/Smit0510/ipl-win-predictor.git
cd ipl-win-predictor
pip install -r requirements.txt
streamlit run IPL_app.py
```

The trained models are included. If they fail to load, use the library versions they were trained with, or retrain them. Retraining needs the ball-by-ball `IPL.csv` file, which is not included.

Predictions are for learning purposes, not for betting.
