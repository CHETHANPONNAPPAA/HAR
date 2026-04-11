import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from pre_process import load_data

# Load Data
X_train, X_test, y_train, y_test = load_data()

# One-hot encoding
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# Model
model = Sequential()

model.add(Conv1D(filters=64, kernel_size=3, activation='relu',
                 input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(MaxPooling1D(pool_size=2))

model.add(LSTM(100))

model.add(Dropout(0.5))
model.add(Dense(100, activation='relu'))
model.add(Dense(6, activation='softmax'))

# Compile
model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# Train
model.fit(X_train, y_train,
          epochs=10,
          batch_size=64,
          validation_data=(X_test, y_test))

# Save model
model.save("model/har_model.h5")

print("Model trained and saved!")