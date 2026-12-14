"""Student Performance Prediction (student demo using made-up data)."""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FILE = "students.csv"
FEATURES = ["attendance", "internal_marks", "study_hours"]

# 1. Load data (create a made-up dataset the first time)
if not os.path.exists(FILE):
    rng = np.random.default_rng(1)
    data = pd.DataFrame({
        "attendance": rng.integers(40, 101, 300),       # percent
        "internal_marks": rng.integers(20, 101, 300),   # out of 100
        "study_hours": rng.integers(0, 9, 300),         # hours per day
    })
    score = (0.3 * data.attendance + 0.5 * data.internal_marks
             + 3 * data.study_hours + rng.normal(0, 6, 300))
    data["result"] = np.where(score >= 62, "Pass", "Fail")
    data.to_csv(FILE, index=False)
data = pd.read_csv(FILE)

# 2. Train the model and check accuracy on unseen students
x_train, x_test, y_train, y_test = train_test_split(
    data[FEATURES], data["result"], test_size=0.2, random_state=1)
model = RandomForestClassifier(random_state=1).fit(x_train, y_train)
print(f"Model accuracy on unseen students: {model.score(x_test, y_test):.0%}")

# 3. Predict for a new student
print("\nEnter a student's details:")
student = pd.DataFrame([[
    float(input("Attendance % (0-100): ")),
    float(input("Internal marks (0-100): ")),
    float(input("Study hours per day: ")),
]], columns=FEATURES)
chance = model.predict_proba(student)[0]
print(f"\nPrediction: {model.predict(student)[0]}")
print(f"Pass chance: {chance[list(model.classes_).index('Pass')]:.0%}")
