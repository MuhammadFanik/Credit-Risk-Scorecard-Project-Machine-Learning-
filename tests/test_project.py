import sys,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import *
from fastapi.testclient import TestClient
from api import app
class Tests(unittest.TestCase):
    def test_cost(self): self.assertEqual(cost([0,1],[.8,.1],.5),6)
    def test_split_data(self):
        X,y=data(True); self.assertEqual(len(X),800); self.assertEqual(set(X.columns),set(FEATURES)); self.assertEqual(set(y),{0,1})
    def test_parity(self):
        folder=ROOT/'artifacts/smoke'; m=json.loads((folder/'browser_model.json').read_text()); score=joblib.load(folder/'scorecard.joblib'); X,_=data(True); r=m['ref']; p=score.predict_proba(pd.DataFrame([r]))[0,1]; self.assertAlmostEqual(p,1/(1+np.exp(-m['intercept'])),places=10)
        for _,r in X.head(20).iterrows():
            z=m['intercept']+sum(m['effects'][c]*(r[c]-m['ref'][c]) for c in NUM)+sum(m['effects'][c][r[c]] for c in CAT); self.assertAlmostEqual(1/(1+np.exp(-z)),score.predict_proba(pd.DataFrame([r]))[0,1],places=9)
    def test_api(self):
        c=TestClient(app); m=json.loads((ROOT/'artifacts/smoke/browser_model.json').read_text()); self.assertEqual(c.get('/health').status_code,200); r=c.post('/predict',json=m['ref']); self.assertEqual(r.status_code,200); self.assertAlmostEqual(r.json()['bad_risk_probability'],1/(1+np.exp(-m['intercept'])),places=9); self.assertEqual(c.post('/predict',json={**m['ref'],'checking':'invalid'}).status_code,422)
if __name__=='__main__': unittest.main()
