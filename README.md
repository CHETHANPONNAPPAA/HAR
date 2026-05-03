# HAR Monitor: Human Activity Recognition Dashboard

HAR Monitor is a real-time web application that uses Deep Learning to recognize human activities from video, images, or sensor data. It leverages a combination of Computer Vision (MediaPipe) and a Hybrid CNN-LSTM model to provide accurate activity tracking and analysis.

## ⚡ Key Features

- **Real-time Webcam Tracking**: Uses MediaPipe Pose to extract skeletal landmarks from your webcam and predict your current activity live.
- **Media Upload Support**: 
    - **Videos**: Processes video frames to analyze movement patterns.
    - **Images**: Uses posture-based heuristic mapping to predict activities like Sitting, Standing, or Laying from a single photo.
- **Inertial Signal Analysis**: Visualizes synthetic inertial signals (Acceleration and Gyroscope) generated from body movements.
- **Random Sample Testing**: Instantly test the model using random samples from the industry-standard UCI-HAR dataset.
- **Custom Training**: A specialized script to fine-tune the model using your own photos to improve accuracy for specific environments or individuals.

## 🛠️ Technology Stack

- **Backend**: Python, Flask
- **Deep Learning**: TensorFlow, Keras (CNN-LSTM Architecture)
- **Computer Vision**: MediaPipe (Pose Detection), OpenCV
- **Frontend**: HTML5, CSS3 (Glassmorphism UI), JavaScript (Vanilla)
- **Data Visualization**: Chart.js

## 📂 Project Structure

- `app.py`: The main Flask server and API endpoints (`/predict`, `/sample`).
- `templates/index.html`: The modern dashboard interface and client-side logic.
- `static/style.css`: Custom styling with a premium "cyberpunk" aesthetic.
- `model/har_model.h5`: The trained Deep Learning model file.
- `train.py`: Script for initial model training on the UCI-HAR dataset.
- `train_from_photos.py`: Advanced script to fine-tune the model using photos in the `Photos/` directory.
- `pre_process.py`: Data loading and preprocessing utilities for the UCI-HAR dataset.
- `Photos/`: Directory containing sample images for testing and training.
- `UCI-HAR Dataset/`: The original dataset used for training the core model.

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- TensorFlow 2.x
- Flask
- MediaPipe
- OpenCV

### Installation
1. Install dependencies:
   ```bash
   pip install flask tensorflow mediapipe opencv-python numpy
   ```

2. Run the application:
   ```bash
   python app.py
   ```

3. Open your browser and navigate to:
   `http://127.0.0.1:5000`

## 🧠 How it Works

1. **Skeleton Extraction**: MediaPipe identifies 33 skeletal landmarks on the human body.
2. **Signal Synthesis**: The system calculates the velocity and acceleration of the mid-hip point and the orientation of the torso.
3. **Deep Learning Prediction**: These signals are fed into a 1D-Convolutional Neural Network (for spatial features) followed by an LSTM layer (for temporal features).
4. **Activity Classification**: The model outputs a probability across 6 categories:
    - Walking
    - Walking Upstairs
    - Walking Downstairs
    - Sitting
    - Standing
    - Laying

## 📸 Training with Your Own Photos

To improve the model's accuracy on your specific postures:
1. Place your photos in the `Photos/` folder (name them `sitting_1.png`, `walking_1.png`, etc.).
2. Run the training script:
   ```bash
   python train_from_photos.py
   ```
3. The model will be fine-tuned on the new signatures and saved automatically.

---
*Developed for Deep Learning Project (DLP) - Human Activity Recognition.*
