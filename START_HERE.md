# Start here
Use Python 3.13 (the tested version). Open this folder in PyCharm; create a virtual environment. In the terminal:
```powershell
python -m pip install -r requirements.txt
python train.py --smoke
python -m unittest discover -s tests -v
python train.py --full
```
The last command downloads the historical UCI dataset, trains the real benchmark and runs LIME. If download fails, save the raw file from https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data as `data/german.data` and rerun. Do not rename an unrelated file. Results are in `artifacts/real/`. Open its `index.html` in Chrome. For the API, in PowerShell run `$env:CREDIT_MODE="real"` then `python -m uvicorn api:app --reload`; visit http://127.0.0.1:8000/docs. Smoke is the default API mode. Only load trusted joblib artifacts.

Read PROJECT_GUIDE and DECISION_MEMO before publishing.