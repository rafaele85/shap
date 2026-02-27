import shap
from train import model
from predict import person

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(person)

print(shap_values)
