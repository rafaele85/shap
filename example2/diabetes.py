import shap
import pandas as pd
import numpy as np

X, y = shap.datasets.diabetes()

# Readable feature names
rename = {
    'age': 'Age', 'sex': 'Sex', 'bmi': 'BMI', 'bp': 'Blood Pressure',
    's1': 'Total Cholesterol', 's2': 'LDL Cholesterol', 
    's3': 'HDL Cholesterol', 's4': 'Cholesterol Ratio',
    's5': 'Triglycerides', 's6': 'Blood Sugar'
}
X.columns = [rename[c] for c in X.columns]

# Binary target: top 40% = high risk

threshold = np.quantile(y, 0.6)
y_binary = (y > threshold).astype(int)
print(f"High risk patients: {y_binary.sum()}/{len(y_binary)}")


