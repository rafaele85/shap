import xgboost as xgb
from diabetes import X,y, y_binary
import shap

model = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42)
model.fit(X, y_binary)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

