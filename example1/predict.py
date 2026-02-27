from ds import X;
from train import model;

person = X.iloc[[0]]  # keep as DataFrame
prediction = model.predict(person)
proba = model.predict_proba(person)

print("Prediction:", prediction)
print("Probabilities:", proba)
