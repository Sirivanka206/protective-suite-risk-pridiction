import joblib
import numpy as np
model = joblib.load("model.pkl")
print("Enter Environment Details")
temp = float(input("Temperature: "))
humidity = float(input("Humidity: "))
result = model.predict([[temp, humidity]])
print("Prediction:", result[0])
