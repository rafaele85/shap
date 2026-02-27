from diabetes import X;
from train import model;
from explain import shap_values;
import numpy as np;


patient_idx = 251
prob = model.predict_proba(X.iloc[[patient_idx]])[0][1]
sv = shap_values[patient_idx]
features = X.columns

# Top 3 contributors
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


probs = model.predict_proba(X)[::, 1]
high_risk_idx = int(np.argmax(probs))
print(f"Highest risk patient: #{high_risk_idx} at {probs[high_risk_idx]:.0%}")
