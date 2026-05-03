from pre_process import load_data
import numpy as np

X_train, X_test, y_train, y_test = load_data()

activities = [
    "Walking", "Walking Upstairs", "Walking Downstairs",
    "Sitting", "Standing", "Laying"
]

for i in range(6):
    idx = np.where(y_test == i)[0][0]
    sample = X_test[idx]
    print(f"Activity: {activities[i]}")
    print(f"  Mean: {np.mean(sample, axis=0)}")
    print(f"  Std: {np.std(sample, axis=0)}")
    print(f"  First Sample: {sample[0]}")
    print("-" * 20)
