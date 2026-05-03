from flask import Flask, request, jsonify, render_template, send_from_directory
import numpy as np
from tensorflow.keras.models import load_model
from pre_process import load_data
import os

# Load model once
model_path = "model/har_model.h5"
model = load_model(model_path)

app = Flask(__name__, static_folder='static', template_folder='templates')

# Activity labels
activities = [
    "Walking", "Walking Upstairs", "Walking Downstairs",
    "Sitting", "Standing", "Laying"
]

# Load test data for samples
_, X_test, _, _ = load_data()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/sample', methods=['GET'])
def get_sample():
    idx = np.random.randint(0, len(X_test))
    sample = X_test[idx]
    return jsonify({
        "data": sample.tolist(),
        "index": int(idx)
    })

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
            "class": result,
            "confidence": float(np.max(prediction))
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)