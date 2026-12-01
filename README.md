# Credit Risk Scorecard & Model Risk Lab

Educational binary classification benchmark with cost-sensitive evaluation and offline interactive scorecard.

Synthetic smoke run only: 800 generated rows; split [480, 160, 160]; champion Tuned Logistic; threshold 0.23; test ROC-AUC 0.800, AP 0.753, Brier 0.194, recall 0.986, precision 0.490; cost 80 vs 143 at 0.50. Confusion [TN, FP, FN, TP] = [12, 75, 1, 72]. These results are not evidence of actual credit-risk performance.

## Method
The label is bad risk (1) vs good risk (0), not a verified modern default probability. Use 60% train, 20% validation, 20% test with stratification. Fit imputers, scaler, rare-category pooling, one-hot encoding, variance and correlation filters inside each training fold. Numeric VIF = 1/(1-R²); high values suggest redundant predictors, not causality. This is diagnostic only. Rare pooling is appropriate here because the dataset has no truly high-cardinality field; target encoding is not necessary. The original German dataset has documented coding problems; use the code labels cautiously and consider the corrected South German dataset in future. No timestamps or rejected-applicant outcomes exist; decision-time availability is an assumption, not verified. Exclude demographic and proxy-rich fields, but this is not a fairness certification.

Logistic regression models log odds; kNN uses distances; Gaussian NB assumes conditional independence; trees split by impurity; random forests average randomized trees; AdaBoost reweights difficult cases; gradient boosting follows loss gradients; XGBoost, LightGBM and CatBoost are regularized tree boosting implementations. CatBoost is deliberately fed the same one-hot features for comparison, not native categories. Voting averages probabilities; stacking learns from out-of-fold base outputs; blending fits a meta-model on a separate holdout. Nested CV estimates the tuned logistic procedure using independent outer folds; Optuna TPE searches the regularization C, not every model's parameters. Report raw OOF ROC-AUC for most candidates; tuned logistic OOF is exploratory because hyperparameters were chosen on that training set. Blending has no comparable CV estimate. Calibrate candidates with sigmoid CV except blending (not separately calibrated). Select by validation cost at 1/6 and tie-break by AUC, then choose a validation threshold on a 0.01 grid. No model or threshold is chosen on test. Cost = FP + 5 FN (illustrative UCI cost ratio). If calibrated probabilities and constant costs apply, theoretical cutoff is 1/(1+5). ROC-AUC measures ranking, AP summarizes precision-recall, Brier measures squared probability error. McNemar's exact test compares paired classification correctness with logistic at the same threshold, not AUC or cost; exploratory, not proof of business superiority. 

The browser exports a separate uncalibrated logistic model for exact offline scoring. For logit z, p=1/(1+exp(-z)); each input adds a linear log-odds effect relative to reference. Linear SHAP uses independent-background transformed-feature contributions beta_i(x_i - mean_i), summing to logit minus background baseline. This is not conditional SHAP or the champion's explanation. PDP averages model response over training records with a feature varied, not a causal intervention. Optional LIME fits a local surrogate to perturbed transformed inputs; one-hot combinations may be unrealistic. These explanations are research artifacts, not legally sufficient reasons for lending decisions.

## Setup
Use Python 3.13 (the tested version). Open this folder in PyCharm; create a virtual environment. In the terminal:
```powershell
python -m pip install -r requirements.txt
python train.py --smoke
python -m unittest discover -s tests -v
python train.py --full
```
The last command downloads the historical UCI dataset, trains the real benchmark and runs LIME. If download fails, save the raw file from https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data as `data/german.data` and rerun. Do not rename an unrelated file. Results are in `artifacts/real/`. Open its `index.html` in Chrome. For the API, in PowerShell run `$env:CREDIT_MODE="real"` then `python -m uvicorn api:app --reload`; visit http://127.0.0.1:8000/docs. Smoke is the default API mode. Only load trusted joblib artifacts.

## Publish
After real training and review, copy `artifacts/real/index.html` to `docs/index.html`. Commit and push. In GitHub repository Settings → Pages → Build and deployment → Deploy from a branch → main → /docs → Save. Leave custom domain empty. The default URL is `https://YOUR-USERNAME.github.io/credit-risk-scorecard/`. GitHub Pages supports free public repositories; no backend or paid domain is needed for this browser scorecard. Source: https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages . The API is local-only unless independently hosted. Do not collect applicants' data or use this educational site for lending. Verify in an incognito browser. No deployment has been performed.

GitHub: [placeholder] | Live demo: [placeholder]

![Synthetic demo](artifacts/smoke/browser.png)

Dataset: Hofmann, H. (1994). Statlog (German Credit Data), UCI, https://doi.org/10.24432/C5NC77, CC BY 4.0. Real dataset not bundled because download was blocked. Corrected source: https://archive.ics.uci.edu/dataset/573/south+german+credit+update.
