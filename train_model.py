from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
import joblib

"""
Training script for residential property price estimation model.
Uses artificial neural networks to map property features to market values.
"""

# Dataset containing property characteristics and corresponding prices
# Features: [square_footage, bedroom_count, bathroom_count, floor_levels, parking_capacity]
property_data = np.array([
    [1200, 3, 2, 1, 1],
    [1500, 4, 3, 2, 2],
    [800, 2, 1, 1, 0],
    [2000, 5, 4, 2, 3],
    [1000, 3, 2, 1, 1],
    [1800, 4, 3, 2, 2]
])

# Target variable: market prices for properties
price_targets = np.array([150000, 220000, 90000, 320000, 140000, 260000])

# Initialize and apply feature standardization
data_normalizer = StandardScaler()
normalized_features = data_normalizer.fit_transform(property_data)

# Splitting into training and validation datasets
features_train, features_val, targets_train, targets_val = train_test_split(
    normalized_features, price_targets, test_size=0.2, random_state=88
)

# Constructing neural network architecture
price_predictor = Sequential()
price_predictor.add(Dense(16, activation="relu", input_shape=(5,)))
price_predictor.add(Dense(12, activation="relu"))
price_predictor.add(Dense(1))

# Configuring optimization strategy and loss function
price_predictor.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

# Execute training process
price_predictor.fit(features_train, targets_train, epochs=100, batch_size=4)

# Persisting trained model to disk
price_predictor.save("model.h5")

# Saving the scaler for future use in predictions
joblib.dump(data_normalizer, "scaler.save")