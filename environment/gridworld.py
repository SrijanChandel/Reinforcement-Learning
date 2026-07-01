import numpy as np


class GridWorld:

    def __init__(self, goal):

        # Grid size (5x5)
        self.size = 5
        # Starting position of the robot
        self.start = (2, 1)
        # Current position of the robot
        self.agent_position = self.start
        # Goal position
        self.goal = goal
        # Total actions
        self.num_actions = 4

        # Action Mapping
        # 0 -> Up
        # 1 -> Down
        # 2 -> Left
        # 3 -> Right
        self.actions = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }

    def reset(self):
        """
        Reset the environment.
        """

        self.agent_position = self.start

        return self.get_state()

    def get_state(self):
        """
        Convert (row,column) into state number.
        """

        row, col = self.agent_position

        return row * self.size + col

    def step(self, action):
        """
        Execute one action.
        Returns:
            next_state
            reward
            done
        """

        row, col = self.agent_position

        move_row, move_col = self.actions[action]

        new_row = row + move_row
        new_col = col + move_col

        # Check boundaries
        if (
            new_row < 0
            or new_row >= self.size
            or new_col < 0
            or new_col >= self.size
        ):
            reward = -5
            done = False

            return self.get_state(), reward, done

        # Move Robot
        self.agent_position = (new_row, new_col)

        # Goal reached
        if self.agent_position == self.goal:

            reward = 100
            done = True

        else:

            reward = -1
            done = False

        return self.get_state(), reward, done

    def render(self):
        """
        Print the grid.
        """

        for row in range(self.size):

            for col in range(self.size):

                if (row, col) == self.agent_position:

                    print("R", end=" ")

                elif (row, col) == self.goal:

                    print("G", end=" ")

                else:

                    print(".", end=" ")

            print()

        print()
    def state_to_position(self, state):
        row = state // self.size
        col = state % self.size

        return (row, col)