import numpy as np

from recognition.goal_recognizer import GoalRecognizer
from recognition.observation_generator import generate_observations

hospital_q = np.load("models/hospital_q.npy")
school_q = np.load("models/school_q.npy")
office_q = np.load("models/office_q.npy")

recognizer = GoalRecognizer(
    [hospital_q, school_q, office_q],
    ["Hospital", "School", "Office"]
)

tests = [
    ("Hospital", (0, 0), hospital_q),
    ("School", (0, 4), school_q),
    ("Office", (4, 0), office_q),
]

correct = 0

print("-" * 55)
print(f"{'Actual':<12}{'Predicted':<15}{'Confidence':<15}{'Correct'}")
print("-" * 55)

for actual, goal_pos, q_table in tests:

    observations = generate_observations(
        goal=goal_pos,
        q_table=q_table,
        max_steps=3
    )

    predicted, scores, confidence = recognizer.predict_goal(
        observations
    )

    if predicted == actual:
        correct += 1

    print(
        f"{actual:<12}"
        f"{predicted:<15}"
        f"{confidence:>8.2f}%     "
        f"{'Yes' if predicted == actual else 'No'}"
    )

accuracy = (correct / len(tests)) * 100

print("-" * 55)
print(f"Accuracy : {accuracy:.2f}%")