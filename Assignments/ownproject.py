import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# Sample data: [latitude, longitude, speed, heading]
data = np.array([
    [34.05, -118.24, 12.5, 90],   # Normal movement
    [34.06, -118.25, 12.3, 91],   # Normal movement
    [34.50, -118.00, 25.0, 180],  # Anomaly (high speed, sudden turn)
    [34.07, -118.26, 12.1, 92],   # Normal movement
    [33.90, -118.30, 5.0, 270]    # Anomaly (slow speed, unusual location)
])

# Train Isolation Forest
model = IsolationForest(
    n_estimators=100,  # Number of trees (default=100)
    contamination=0.05,  # Expected % of anomalies (~5%)
    random_state=42
)
model.fit(data)

# Predict anomalies (-1 = anomaly, 1 = normal)
predictions = model.predict(data)
anomalies = data[predictions == -1]

print("Detected anomalies:")
print(anomalies)

# Visualize (if 2D features)
plt.scatter(data[:, 0], data[:, 1], c=predictions, cmap='viridis')
plt.xlabel('Latitude')
plt.ylabel('Longitude')
plt.title('Anomaly Detection in Boat Movements')
plt.show()