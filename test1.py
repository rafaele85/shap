# The diabetes dataset is standardized. Let's find the original mean/std
import pandas as pd

from sklearn.datasets import load_diabetes
raw = load_diabetes(scaled=False)
raw_df = pd.DataFrame(raw.data, columns=raw.feature_names)
print(raw_df.describe().round(1))
