import numpy as np

from rl.trainer import train
from recognition.goal_recognizer import GoalRecognizer
from recognition.observation_generator import generate_observations

def main():

    print("=" * 50)
    print("TRAINING AGENTS")
    print("=" * 50)

    # -----------------------------
    # Train one agent for each goal
    # -----------------------------

    print("\nTraining Hospital Agent...")
    hospital_q, _ = train(goal=(0, 0))

    print("Training School Agent...")
    school_q, _ = train(goal=(0, 4))

    print("Training Office Agent...")
    office_q, _ = train(goal=(4, 0))

    np.save("models/hospital_q.npy", hospital_q)
    np.save("models/school_q.npy", school_q)
    np.save("models/office_q.npy", office_q)

    print("\nQ Tables saved successfully!")
    print("\nTraining Complete!")

    # -----------------------------
    # Goal Recognizer
    # -----------------------------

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

    # -------------------------------------------------
    # Example Observation
    #
    # (State, Action)
    #
    # Right
    # Right
    # Up
    # -------------------------------------------------

    observations = generate_observations(
        goal=(0,3),
        q_table=school_q,
        max_steps=3
    )
    print("\nGenerated Observations")
    print(observations)
    goal, scores, confidence = recognizer.predict_goal(
        observations
    )

    print("\n" + "=" * 50)
    print("GOAL RECOGNITION")
    print("=" * 50)

    print("\nObservation Sequence")

    action_names = {
        0: "Up",
        1: "Down",
        2: "Left",
        3: "Right"
    }

    print("\nObserved Path")

    for i, (state, action) in enumerate(observations, start=1):
        print(
            f"Step {i}: "
            f"State {state:2d} "
            f"Action {action_names[action]}"
        )

    print("\nScores")

    print(f"Hospital : {scores[0]:.2f}")
    print(f"School   : {scores[1]:.2f}")
    print(f"Office   : {scores[2]:.2f}")

    print("\n" + "=" * 40)

    print("Predicted Goal")

    print(f"✅ {goal}")

    print(f"\nConfidence : {confidence:.2f}%")

    print("=" * 40)

if __name__ == "__main__":
    main()