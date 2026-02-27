from sklearn.ensemble import RandomForestClassifier

from ds import X, y

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

print("Model trained.")
