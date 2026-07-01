import numpy as np


class GoalRecognizer:

    def __init__(self, q_tables, goals):
        """
        q_tables : list of Q tables
        goals    : list of goal names
        """

        self.q_tables = q_tables
        self.goals = goals

    def predict_goal(self, observations):

        scores = []

        for q_table in self.q_tables:

            score = 0

            for state, action in observations:

                score += q_table[state][action]

            scores.append(score)

        best_index = np.argmax(scores)

        total_score = sum(scores)

        if total_score == 0:
            confidence = 0
        else:
            confidence = (
                scores[best_index] / total_score
            ) * 100

        return (
            self.goals[best_index],
            scores,
            confidence
        )