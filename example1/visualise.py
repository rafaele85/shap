# shap_bar_plot.py
import matplotlib.pyplot as plt
import numpy as np
import shap
from explain import explainer, shap_values  # your precomputed explainer/shap_values
from predict import person, X, prediction    # your features and prediction

# Convert to np.array in case it’s a list
shap_vals_array = np.array(shap_values)

# Handle different SHAP output shapes
if shap_vals_array.ndim == 3:
    # shape = (num_instances, num_features, num_classes)
    shap_vals = shap_vals_array[0][:, 1]  # first person, class 1 (buy)
elif shap_vals_array.ndim == 2:
    # shape = (num_instances, num_features)
    shap_vals = shap_vals_array[0]        # first person
else:
    raise ValueError(f"Unexpected SHAP shape: {shap_vals_array.shape}")

# Features
features = X.columns

# Base value
try:
    base_value = explainer.expected_value[1]  # class 1
except:
    base_value = explainer.expected_value     # fallback

# Plot
plt.figure(figsize=(6,3))
plt.barh(features, shap_vals, color='red')
plt.axvline(0, color='black')
plt.title(f"SHAP values for prediction (base={base_value:.2f}, final={prediction[0]})")
plt.xlabel("Contribution to prediction")
plt.tight_layout()
print("Show plt \n")


# shap_bar_plot.py
import matplotlib.pyplot as plt
import numpy as np
import shap
from explain import explainer, shap_values  # your precomputed explainer/shap_values
from predict import person, X, prediction    # your features and prediction

# Convert to np.array in case it’s a list
shap_vals_array = np.array(shap_values)

# Handle different SHAP output shapes
if shap_vals_array.ndim == 3:
    # shape = (num_instances, num_features, num_classes)
    shap_vals = shap_vals_array[0][:, 1]  # first person, class 1 (buy)
elif shap_vals_array.ndim == 2:
    # shape = (num_instances, num_features)
    shap_vals = shap_vals_array[0]        # first person
else:
    raise ValueError(f"Unexpected SHAP shape: {shap_vals_array.shape}")

# Features
features = X.columns

# Base value
try:
    base_value = explainer.expected_value[1]  # class 1
except:
    base_value = explainer.expected_value     # fallback

# Plot
plt.figure(figsize=(6,3))
plt.barh(features, shap_vals, color='red')
plt.axvline(0, color='black')
plt.title(f"SHAP values for prediction (base={base_value:.2f}, final={prediction[0]})")
plt.xlabel("Contribution to prediction")
plt.tight_layout()


# shap_bar_plot.py
import matplotlib.pyplot as plt
import numpy as np
import shap
from explain import explainer, shap_values  # your precomputed explainer/shap_values
from predict import person, X, prediction    # your features and prediction

# Convert to np.array in case it’s a list
shap_vals_array = np.array(shap_values)

# Handle different SHAP output shapes
if shap_vals_array.ndim == 3:
    # shape = (num_instances, num_features, num_classes)
    shap_vals = shap_vals_array[0][:, 1]  # first person, class 1 (buy)
elif shap_vals_array.ndim == 2:
    # shape = (num_instances, num_features)
    shap_vals = shap_vals_array[0]        # first person
else:
    raise ValueError(f"Unexpected SHAP shape: {shap_vals_array.shape}")

# Features
features = X.columns

# Base value
try:
    base_value = explainer.expected_value[1]  # class 1
except:
    base_value = explainer.expected_value     # fallback


max_width = 40  # max characters for longest bar
max_val = max(abs(shap_vals))
for feat, val in zip(features, shap_vals):
    num_hashes = int((abs(val) / max_val) * max_width)
    bar = "#" * num_hashes
    direction = "→" if val > 0 else "←"
    print(f"{feat:8}: {direction} {bar} ({val:.3f})")
