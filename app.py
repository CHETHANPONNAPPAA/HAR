from flask import Flask, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model

# Load model once
model = load_model("model/har_model.h5")

app = Flask(__name__)

# Activity labels
activities = [
    "Walking", "Walking Upstairs", "Walking Downstairs",
    "Sitting", "Standing", "Laying"
]

@app.route('/')
def home():
    return "HAR Model API Running"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json['data']  # Expecting 128x6 input
        data = np.array(data)

        # Reshape to model input
        sample = data.reshape(1, 128, 6)

        prediction = model.predict(sample)
        result = int(np.argmax(prediction))

        return jsonify({
            "activity": activities[result],
            "class": result
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)