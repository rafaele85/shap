import pandas as pd

data = pd.DataFrame({
    "age": [22, 25, 47, 52, 46, 56, 23, 40, 60, 48],
    "income": [2000, 3000, 7000, 8000, 6000, 9000, 2500, 6500, 10000, 7200],
    "student": [1, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    "buy": [1, 1, 0, 0, 0, 0, 1, 0, 0, 0]
})

X = data[["age", "income", "student"]]
y = data["buy"]

print(data)
