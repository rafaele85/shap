import numpy as np
import xgboost as xgb
import shap

# Load and rename
X, y = shap.datasets.diabetes()
rename = {
    'age': 'Age', 'sex': 'Sex', 'bmi': 'BMI', 'bp': 'Blood Pressure',
    's1': 'Total Cholesterol', 's2': 'LDL Cholesterol',
    's3': 'HDL Cholesterol', 's4': 'Cholesterol Ratio',
    's5': 'Triglycerides', 's6': 'Blood Sugar'
}
X.columns = [rename[c] for c in X.columns]

# Binary classification
threshold = np.quantile(y, 0.6)
y_binary = (y > threshold).astype(int)
print(f"High risk patients: {y_binary.sum()}/{len(y_binary)}")

# Train
model = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42)
model.fit(X, y_binary)

# SHAP
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
features = X.columns

# Find extreme patients
probs = model.predict_proba(X)[:, 1]
high_risk_idx = int(np.argmax(probs))
low_risk_idx = int(np.argmin(probs))

# Narrative
for patient_idx in [low_risk_idx, high_risk_idx]:
    prob = probs[patient_idx]
    sv = shap_values[patient_idx]
    ranked = sorted(zip(features, sv), key=lambda x: -abs(x[1]))
    top_drivers = [(name, val) for name, val in ranked[:3]]

    risk_label = "HIGH" if prob > 0.5 else "LOW"
    drivers_text = ", ".join(
        f"{name} ({'increases' if val > 0 else 'decreases'} risk)"
        for name, val in top_drivers
    )

    print(f"""
═══ Patient #{patient_idx} Clinical Summary ═══

Risk of severe diabetes progression: {prob:.0%} ({risk_label})

Main contributing factors: {drivers_text}

Recommendation: {"Immediate intervention advised." if prob > 0.5 else "Monitor regularly."}
""")
    for name, val in ranked:
        direction = "↑" if val > 0 else "↓"
        print(f"  {name:>20} SHAP {val:+.2f} {direction}")
    print()
