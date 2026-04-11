import numpy as np
from tensorflow.keras.models import load_model
from pre_process import load_data

# Load model
model = load_model("model/har_model.h5")

# Load test data
_, X_test, _, y_test = load_data()

# Predict one sample
sample = X_test[0].reshape(1, X_test.shape[1], X_test.shape[2])

prediction = model.predict(sample)
predicted_class = np.argmax(prediction)

activities = [
    "Walking", "Walking Upstairs", "Walking Downstairs",
    "Sitting", "Standing", "Laying"
]

print("Predicted Activity:", activities[predicted_class])