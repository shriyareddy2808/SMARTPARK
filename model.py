import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor

# Load dataset
df = pd.read_csv("parking_data.csv")

# Encode categorical data
le_day = LabelEncoder()
le_location = LabelEncoder()
le_traffic = LabelEncoder()
le_weather = LabelEncoder()
le_zone = LabelEncoder()

df['day'] = le_day.fit_transform(df['day'])
df['location'] = le_location.fit_transform(df['location'])
df['traffic'] = le_traffic.fit_transform(df['traffic'])
df['weather'] = le_weather.fit_transform(df['weather'])
df['zone'] = le_zone.fit_transform(df['zone'])

# Features & target
X = df[['hour','day','location','traffic','weather','zone','is_weekend','event']]
y = df['available_slots']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Advanced model
model = GradientBoostingRegressor()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Model trained successfully!")
print("MAE:", mae)
print("R2 Score:", r2)

import matplotlib.pyplot as plt

plt.scatter(y_test, predictions)
plt.xlabel("Actual Slots")
plt.ylabel("Predicted Slots")
plt.title("Prediction Accuracy")
plt.show()