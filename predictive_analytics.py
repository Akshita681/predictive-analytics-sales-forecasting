# Predictive Analytics Using Historical Data
# Sales Forecasting Project

# AIM:
# Build a predictive analytics model using historical sales data
# to forecast future sales trends using Linear Regression.

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("sales_data.csv")

# Display first 5 rows
print("First 5 Rows of Dataset:")
print(df.head())

# DATA PREPROCESSING
# Convert Date column into datetime format
df['Date'] = pd.to_datetime(df['Date'])

# Create numerical feature from Date
df['Days'] = (df['Date'] - df['Date'].min()).dt.days

# Features and Target
X = df[['Days']]
y = df['Sales']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# MODEL EVALUATION
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# FUTURE PREDICTION
future_days = np.array(range(df['Days'].max() + 1,
                             df['Days'].max() + 31)).reshape(-1, 1)

future_predictions = model.predict(future_days)

# Create future dates
future_dates = pd.date_range(
    start=df['Date'].max() + pd.Timedelta(days=1),
    periods=30
)

# Create prediction dataframe
future_df = pd.DataFrame({
    'Future_Date': future_dates,
    'Predicted_Sales': future_predictions
})

print("\nFuture Sales Predictions:")
print(future_df.head())

# SAVE PREDICTIONS
future_df.to_csv("future_sales_predictions.csv", index=False)

print("\n✅ Future predictions saved as 'future_sales_predictions.csv'")

# VISUALIZATION

# Historical Sales
plt.figure(figsize=(10, 5))
plt.plot(df['Date'], df['Sales'], label='Historical Sales')

# Future Predictions
plt.plot(future_dates, future_predictions, label='Predicted Sales')

# Labels and Title
plt.title("Sales Forecasting using Predictive Analytics")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()

# Show Graph
plt.show()
