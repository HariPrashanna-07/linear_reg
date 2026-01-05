import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


file = pd.read_csv("data_10000.csv")

X = file[["Hours"]]
y = file["Score"]

model = LinearRegression()
model.fit(X, y)

pred = model.predict(X)

print(f"Model accuracy: {r2_score(y, pred) * 100:.2f}%")
plt.scatter(X, y, label="Actual")
plt.plot(X, pred, color='red', label="Line")
plt.xlabel("Hours")
plt.ylabel("Score")
plt.title("Linear Regression: Hours vs Score")
plt.legend()
plt.grid(True)
plt.show()


a=int(input("Which hour you need to predict :"))
print(f"Predicted score for {a} hours:", model.predict([[a]])[0])

