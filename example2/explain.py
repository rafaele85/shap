from train import model, X
import shap


explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Explain patient #0

# Text summary of what's driving this prediction
feature_names = X.columns
for name, val, sv in sorted(zip(feature_names, X.iloc[0], shap_values[0]), key=lambda x: -abs(x[2])):
    direction = "↑" if sv > 0 else "↓"
    print(f"  {name:>5} = {val:+.3f}  →  SHAP {sv:+.2f} {direction}")
print(f"\nBase value: {explainer.expected_value:.1f}")
print(f"Prediction: {explainer.expected_value + shap_values[0].sum():.1f}")
