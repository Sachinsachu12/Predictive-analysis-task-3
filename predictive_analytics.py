import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load Excel file
df = pd.read_excel("sales_data.xlsx")

print("\nDataset:")
print(df.head())

# Data Cleaning
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Convert Date
df["Date"] = pd.to_datetime(df["Date"])

# Create numeric feature
df["Month_Number"] = np.arange(len(df))

# Features and Target
X = df[["Month_Number"]]
y = df["Sales"]

# Train Model
model = LinearRegression()
model.fit(X, y)

# Predictions
predictions = model.predict(X)

# Evaluation
mae = mean_absolute_error(y, predictions)
rmse = np.sqrt(mean_squared_error(y, predictions))
r2 = r2_score(y, predictions)

print("\nModel Evaluation")
print("MAE :", round(mae,2))
print("RMSE:", round(rmse,2))
print("R² Score:", round(r2,4))

# Future Forecast (Next 6 Months)
future_months = np.arange(
    len(df),
    len(df)+6
).reshape(-1,1)

future_sales = model.predict(future_months)

print("\nForecast For Next 6 Months")

for i,value in enumerate(future_sales,1):
    print(f"Month {i}: {round(value,2)}")

# Visualization
plt.figure(figsize=(10,5))

plt.plot(
    df["Month_Number"],
    y,
    marker='o',
    label="Historical Sales"
)

plt.plot(
    future_months,
    future_sales,
    color="red",
    marker='o',
    label="Forecast"
)

plt.title("Predictive Analytics Using Historical Data")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.legend()

plt.savefig("forecast.png")
plt.show()

print("\nGraph saved as forecast.png")