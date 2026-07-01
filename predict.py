import numpy as np

from recognition.goal_recognizer import GoalRecognizer
from recognition.observation_generator import generate_observations


hospital_q = np.load("models/hospital_q.npy")
school_q = np.load("models/school_q.npy")
office_q = np.load("models/office_q.npy")

recognizer = GoalRecognizer(
    q_tables=[
        hospital_q,
        school_q,
        office_q
    ],
    goals=[
        "Hospital",
        "School",
        "Office"
    ]
)

observations = generate_observations(
    goal=(0,4),
    q_table=school_q,
    max_steps=3
)

goal, scores, confidence = recognizer.predict_goal(
    observations
)

print("\nPrediction")

print(f"Goal : {goal}")

print(f"Confidence : {confidence:.2f}%")