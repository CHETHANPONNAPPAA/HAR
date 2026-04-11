import numpy as np
import os

def load_X(X_signals_paths):
    X_signals = []

    for path in X_signals_paths:
        data = np.loadtxt(path)
        X_signals.append(data)

    return np.transpose(np.array(X_signals), (1, 2, 0))


def load_y(y_path):
    y = np.loadtxt(y_path) - 1
    return y.astype(int)


def load_data(base_path="UCI-HAR Dataset/"):
    INPUT_SIGNAL_TYPES = [
        "body_acc_x_", "body_acc_y_", "body_acc_z_",
        "body_gyro_x_", "body_gyro_y_", "body_gyro_z_"
    ]

    X_train_paths = [
        base_path + "train/Inertial Signals/" + signal + "train.txt"
        for signal in INPUT_SIGNAL_TYPES
    ]

    X_test_paths = [
        base_path + "test/Inertial Signals/" + signal + "test.txt"
        for signal in INPUT_SIGNAL_TYPES
    ]

    X_train = load_X(X_train_paths)
    X_test = load_X(X_test_paths)

    y_train = load_y(base_path + "train/y_train.txt")
    y_test = load_y(base_path + "test/y_test.txt")

    return X_train, X_test, y_train, y_test