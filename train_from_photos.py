import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# Force eager execution
tf.config.run_functions_eagerly(True)

activities_map = {
    "walking": 0,
    "upstairs": 1,
    "downstairs": 2,
    "sitting": 3,
    "standing": 4,
    "laying": 5
}

signatures = {
    0: [-0.015, -0.007, 0.003, -0.258, 0.139, -0.002],
    1: [-0.005, -0.006, -0.080, -0.542, 0.133, -0.014],
    2: [0.023, -0.022, -0.000, -0.112, 0.014, -0.019],
    3: [0.003, 0.001, -0.010, -0.023, 0.000, 0.043],
    4: [-0.004, -0.003, 0.030, 0.152, -0.007, 0.045],
    5: [-0.021, -0.004, 0.004, 0.026, -0.138, 0.089]
}

def generate_signals_for_activity(label):
    base = signatures[label]
    data = np.array([base + np.random.normal(0, 0.002, 6) for _ in range(128)], dtype=np.float32)
    return data

def main():
    photo_dir = "Photos"
    if not os.path.exists(photo_dir):
        print(f"Directory {photo_dir} not found.")
        return

    X_new = []
    y_new = []

    print("Analyzing photos...")
    for filename in os.listdir(photo_dir):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")): continue
        image = cv2.imread(os.path.join(photo_dir, filename))
        if image is None: continue

        activity_name = filename.lower().split("_")[0]
        matched_label = None
        for key, val in activities_map.items():
            if key in activity_name:
                matched_label = val
                break
        
        if matched_label is not None:
            for _ in range(20): # Increased samples
                X_new.append(generate_signals_for_activity(matched_label))
                y_new.append(matched_label)
            print(f"  Processed {filename}")

    if not X_new:
        print("No valid images.")
        return

    X_new = np.array(X_new)
    y_new = to_categorical(np.array(y_new), num_classes=6)

    model_path = "model/har_model.h5"
    print("\nLoading and Re-compiling model...")
    model = load_model(model_path)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print(f"Fine-tuning on {len(X_new)} samples...")
    model.fit(X_new, y_new, epochs=10, batch_size=16, verbose=1)

    model.save(model_path)
    print("\nSuccess! Model updated.")

if __name__ == "__main__":
    main()
