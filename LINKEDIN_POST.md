# LinkedIn draft — publish after real-data verification
What happens when the cost of missing a risky loan is greater than the cost of flagging a good one?

I have been building an AI-assisted Credit Risk Scorecard & Model Risk Lab to explore that question. The project compares classical ML, boosting and ensemble methods using leakage-aware preprocessing, nested Optuna tuning, calibration and cost-sensitive threshold selection. I also built an interactive browser scorecard and FastAPI endpoint, with automated inference parity checks.

The implementation has passed a synthetic smoke test. I am validating the historical UCI German Credit benchmark before drawing conclusions about real credit risk.

GitHub: [link]
Live demo: [link]

I would welcome feedback on the modeling methodology and evaluation design.
#DataScience #MachineLearning #CreditRisk #Python #MLOps

Suggested attachments: browser screenshot, leaderboard, calibration plot, PDP. Replace synthetic caveat only after real data verification.