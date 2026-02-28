import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
import xgboost as xgb
import shap

# Get normalization parameters
raw = load_diabetes(scaled=False)
raw_df = pd.DataFrame(raw.data, columns=raw.feature_names)
means = raw_df.mean()
stds = raw_df.std()

def real_to_normalized(real_values):
    """Convert real-world values to normalized values the model expects."""
    return (real_values - means) / (stds * len(raw_df) ** 0.5)


# Check: does (raw - mean) / (std * sqrt(n)) match the normalized data?
scaled = load_diabetes(scaled=True)
scaled_df = pd.DataFrame(scaled.data, columns=scaled.feature_names)

manual = (raw_df - raw_df.mean()) / (raw_df.std() * len(raw_df) ** 0.5)
print("Match:", np.allclose(manual.values, scaled_df.values))


ratio = scaled_df.iloc[0] / (raw_df.iloc[0] - raw_df.mean())
print(ratio.round(6))

ratio2 = scaled_df.iloc[1] / (raw_df.iloc[1] - raw_df.mean())
print(ratio2.round(6))
print("Same ratios:", np.allclose(ratio, ratio2))

# Store the scaling factors
scale = ratio
center = raw_df.mean()

rename = {
    'age': 'Age', 'sex': 'Sex', 'bmi': 'BMI', 'bp': 'Blood Pressure',
    's1': 'Total Cholesterol', 's2': 'LDL Cholesterol',
    's3': 'HDL Cholesterol', 's4': 'Cholesterol Ratio',
    's5': 'Triglycerides', 's6': 'Blood Sugar'
}


X, y = shap.datasets.diabetes()

threshold = np.quantile(y, 0.6)
y_binary = (y > threshold).astype(int)
model = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42)
model.fit(X, y_binary)




def patient_from_real(age, sex, bmi, bp, s1, s2, s3, s4, s5, s6):
    """Convert real-world values to model input."""
    raw = pd.Series({
        'age': age, 'sex': sex, 'bmi': bmi, 'bp': bp,
        's1': s1, 's2': s2, 's3': s3, 's4': s4, 's5': s5, 's6': s6
    })
    normalized = (raw - center) * scale
    df = pd.DataFrame([normalized])
    df.columns = [rename[c] for c in df.columns]
    return df


def assess_patient(age, sex, bmi, bp, s1, s2, s3, s4, s5, s6):
    patient = patient_from_real(age, sex, bmi, bp, s1, s2, s3, s4, s5, s6)
    prob = model.predict_proba(patient)[0][1]
    sv = explainer.shap_values(patient)[0]
    ranked = sorted(zip(features, sv), key=lambda x: -abs(x[1]))

    top_n = ranked[:3]
    total_impact = sum(abs(val) for _, val in top_n)
    drivers_text = ", ".join(
        f"{name} ({abs(val)/total_impact:.0%}, {'↑' if val > 0 else '↓'})"
        for name, val in top_n
    )

    risk_label = "HIGH" if prob > 0.5 else "LOW"
    sex_label = "Male" if sex == 1 else "Female"

    print(f"""
═══ Custom Patient Assessment ═══

{sex_label}, age {age}, BMI {bmi}, BP {bp}

Risk of severe diabetes progression: {prob:.0%} ({risk_label})

Main contributing factors: {drivers_text}

Recommendation: {"Immediate intervention advised." if prob > 0.5 else "Monitor regularly."}
""")

# Test with a worrying profile
assess_patient(age=55, sex=1, bmi=35, bp=120, s1=220, s2=160, s3=30, s4=6, s5=5.5, s6=105)
