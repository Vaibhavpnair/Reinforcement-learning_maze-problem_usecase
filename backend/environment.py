"""
GridWorld Environment for Reinforcement Learning
Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets
Student Register No: RA2311026010088
"""

from typing import Tuple, Dict, Any, List

class GridWorld:
    """
    5x5 Grid World Navigation Environment with Obstacles.
    
    Grid layout (5x5):
    - Start state: (0, 0)
    - Goal state: (4, 4)
    - Obstacles: (1, 1), (1, 3), (2, 2), (3, 1), (3, 3)
    
    Actions:
    - 0: UP    (-1, 0)
    - 1: RIGHT (0, +1)
    - 2: DOWN  (+1, 0)
    - 3: LEFT  (0, -1)
    
    Rewards:
    - Goal: +10.0
    - Obstacle hit: -5.0 (agent stays in place)
    - Boundary collision: -1.0 (agent stays in place)
    - Normal step: -1.0
    """

    ACTION_UP = 0
    ACTION_RIGHT = 1
    ACTION_DOWN = 2
    ACTION_LEFT = 3

    ACTION_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]
    ACTION_DELTAS = {
        0: (-1, 0),  # UP
        1: (0, 1),   # RIGHT
        2: (1, 0),   # DOWN
        3: (0, -1)   # LEFT
    }

    def __init__(self, size: int = 5, max_steps: int = 150):
        self.size = size
        self.max_steps = max_steps
        self.start_state: Tuple[int, int] = (0, 0)
        self.goal_state: Tuple[int, int] = (4, 4)
        self.obstacles = {(1, 1), (1, 3), (2, 2), (3, 1), (3, 3)}
        
        # Current runtime state
        self.current_state: Tuple[int, int] = self.start_state
        self.steps_taken: int = 0
        self.done: bool = False

    def reset(self) -> Tuple[int, int]:
        """Reset environment to start state."""
        self.current_state = self.start_state
        self.steps_taken = 0
        self.done = False
        return self.current_state

    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool, Dict[str, Any]]:
        """
        Execute one action in the environment.
        
        Returns:
            next_state: Tuple[int, int]
            reward: float
            done: bool
            info: dict with transition metadata
        """
        if self.done:
            return self.current_state, 0.0, True, {"msg": "Episode already finished"}

        self.steps_taken += 1
        delta = self.ACTION_DELTAS[action]
        candidate_row = self.current_state[0] + delta[0]
        candidate_col = self.current_state[1] + delta[1]
        candidate_state = (candidate_row, candidate_col)

        # Check boundary collision
        if not (0 <= candidate_row < self.size and 0 <= candidate_col < self.size):
            next_state = self.current_state
            reward = -1.0
            info = {"event": "boundary_hit", "bumped": True}
        # Check obstacle collision
        elif candidate_state in self.obstacles:
            next_state = self.current_state
            reward = -5.0
            info = {"event": "obstacle_hit", "bumped": True}
        # Check goal reached
        elif candidate_state == self.goal_state:
            next_state = candidate_state
            reward = 10.0
            self.done = True
            info = {"event": "goal_reached", "bumped": False}
        # Normal step
        else:
            next_state = candidate_state
            reward = -1.0
            info = {"event": "normal_step", "bumped": False}

        # Check max steps limit to prevent infinite wandering
        if self.steps_taken >= self.max_steps and not self.done:
            self.done = True
            info["truncated"] = True

        self.current_state = next_state
        return next_state, reward, self.done, info

    def get_valid_actions(self) -> List[int]:
        return [0, 1, 2, 3]

    def is_obstacle(self, r: int, c: int) -> bool:
        return (r, c) in self.obstacles

    def is_goal(self, r: int, c: int) -> bool:
        return (r, c) == self.goal_state

    def is_start(self, r: int, c: int) -> bool:
        return (r, c) == self.start_state

    def to_dict(self) -> Dict[str, Any]:
        """Export grid configuration for the frontend."""
        return {
            "size": self.size,
            "start": list(self.start_state),
            "goal": list(self.goal_state),
            "obstacles": [list(obs) for obs in sorted(list(self.obstacles))],
            "action_names": self.ACTION_NAMES,
            "rewards": {
                "goal": 10.0,
                "obstacle": -5.0,
                "step": -1.0,
                "boundary": -1.0
            }
        }
