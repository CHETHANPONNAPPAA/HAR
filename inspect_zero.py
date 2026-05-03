import numpy as np
from tensorflow.keras.models import load_model
import os

model = load_model("model/har_model.h5")
activities = [
    "Walking", "Walking Upstairs", "Walking Downstairs",
    "Sitting", "Standing", "Laying"
]

# Zero input
data = np.zeros((1, 128, 6))
prediction = model.predict(data)
result = np.argmax(prediction)
print(f"Zero Input Prediction: {activities[result]} ({np.max(prediction)})")

# Input with some orientation (as I was doing)
data = np.zeros((1, 128, 6))
data[0, :, 5] = -1.5 # Angle
prediction = model.predict(data)
result = np.argmax(prediction)
print(f"Orientation -1.5 Prediction: {activities[result]} ({np.max(prediction)})")
