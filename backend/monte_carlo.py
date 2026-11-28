"""
Monte Carlo Agent: First-Visit MC Control (Epsilon-Greedy)
Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets
Student Register No: RA2311026010088
"""

import numpy as np
from typing import Dict, List, Tuple, Any
from environment import GridWorld

class MonteCarloAgent:
    """
    On-policy First-Visit Monte Carlo Control with Epsilon-Greedy Policy.
    
    Key Characteristics of Monte Carlo:
    - Target: G_t = sum_{k=0}^{T-t-1} gamma^k * R_{t+k+1} (Full episode actual return)
    - Zero bias: E[G_t | S_t, A_t] = q_pi(S_t, A_t)
    - High variance: Return depends on sequence of future stochastic transitions/actions
    - Offline / Episodic: Must wait until episode terminates before making ANY update
    """

    def __init__(
        self,
        env: GridWorld,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.1,
        seed: int = 42
    ):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        
        # Q-table: 5x5 grid x 4 actions
        # Using flat float array or dict for states
        self.size = env.size
        self.num_actions = len(env.get_valid_actions())
        self.q_table = np.zeros((self.size, self.size, self.num_actions), dtype=np.float64)
        
        # State visit counts for MC analysis
        self.visit_counts = np.zeros((self.size, self.size, self.num_actions), dtype=np.int64)
        
        # Logging structures
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.cumulative_rewards: List[float] = []
        self.value_evolution: List[Dict[str, Any]] = []
        self.target_variances: List[float] = []

    def choose_action(self, state: Tuple[int, int], greedy: bool = False) -> int:
        """Choose action using epsilon-greedy or purely greedy policy."""
        r, c = state
        if greedy or self.rng.random() > self.epsilon:
            # Greedy action with random tie-breaking
            q_values = self.q_table[r, c]
            max_q = np.max(q_values)
            best_actions = np.where(np.isclose(q_values, max_q, atol=1e-8))[0]
            return int(self.rng.choice(best_actions))
        else:
            # Explore randomly
            return int(self.rng.integers(0, self.num_actions))

    def generate_episode(self) -> List[Tuple[Tuple[int, int], int, float]]:
        """
        Generate a complete episode following the current epsilon-greedy policy.
        Returns list of (state, action, reward) tuples.
        """
        episode: List[Tuple[Tuple[int, int], int, float]] = []
        state = self.env.reset()
        done = False

        while not done:
            action = self.choose_action(state)
            next_state, reward, done, _ = self.env.step(action)
            episode.append((state, action, reward))
            state = next_state

        return episode

    def train_episode(self) -> Tuple[float, int, List[float]]:
        """
        Execute one full Monte Carlo training episode.
        Waits until complete episode generation, then updates backwards.
        """
        episode = self.generate_episode()
        episode_length = len(episode)
        total_reward = sum(step[2] for step in episode)

        # Compute discounted returns G_t backwards
        G = 0.0
        # Track first visit of (state, action)
        visited = set()
        episode_targets: List[float] = []

        # Find first-visit indices for each (s, a)
        first_visit_idx = {}
        for idx, (s, a, _) in enumerate(episode):
            if (s, a) not in first_visit_idx:
                first_visit_idx[(s, a)] = idx

        # Loop backwards through episode
        for t in reversed(range(episode_length)):
            s, a, r = episode[t]
            G = self.gamma * G + r

            # Check if this is the first visit of (s, a)
            if first_visit_idx[(s, a)] == t:
                r_pos, c_pos = s
                # MC Update Rule: Q(s, a) <- Q(s, a) + alpha * (G - Q(s, a))
                old_q = self.q_table[r_pos, c_pos, a]
                mc_target = G
                self.q_table[r_pos, c_pos, a] += self.alpha * (mc_target - old_q)
                self.visit_counts[r_pos, c_pos, a] += 1
                episode_targets.append(mc_target)

        return total_reward, episode_length, episode_targets

    def get_value_function(self) -> List[List[float]]:
        """Compute state value function V(s) = max_a Q(s, a)."""
        V = np.max(self.q_table, axis=2)
        # Goal state value
        goal_r, goal_c = self.env.goal_state
        V[goal_r, goal_c] = self.env.to_dict()["rewards"]["goal"]
        # Obstacles: set to negative obstacle penalty or 0
        for obs_r, obs_c in self.env.obstacles:
            V[obs_r, obs_c] = self.env.to_dict()["rewards"]["obstacle"]
        return [[float(round(val, 3)) for val in row] for row in V]

    def get_policy_grid(self) -> List[List[str]]:
        """Return directional arrows for best action at each cell."""
        arrow_map = {0: "↑", 1: "→", 2: "↓", 3: "←"}
        policy = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                if (r, c) == self.env.goal_state:
                    row.append("★")
                elif (r, c) in self.env.obstacles:
                    row.append("✕")
                else:
                    best_a = int(np.argmax(self.q_table[r, c]))
                    row.append(arrow_map[best_a])
            policy.append(row)
        return policy

    def extract_optimal_path(self, max_steps: int = 25) -> List[Dict[str, Any]]:
        """Simulate greedy policy to extract learned path from Start to Goal."""
        path = []
        state = self.env.reset()
        done = False
        steps = 0
        visited_states = set()

        while not done and steps < max_steps:
            r, c = state
            q_vals = [float(round(q, 3)) for q in self.q_table[r, c]]
            action = self.choose_action(state, greedy=True)
            action_name = self.env.ACTION_NAMES[action]

            path.append({
                "step": steps,
                "state": [r, c],
                "action": action,
                "action_name": action_name,
                "q_values": q_vals,
                "value": float(round(max(q_vals), 3))
            })

            visited_states.add(state)
            next_state, reward, done, _ = self.env.step(action)
            steps += 1
            state = next_state

            # Prevent infinite cycles in path extraction
            if not done and next_state in visited_states and len(visited_states) > 1:
                # Cycle detected
                path.append({
                    "step": steps,
                    "state": list(next_state),
                    "action": -1,
                    "action_name": "CYCLE",
                    "q_values": [0.0]*4,
                    "value": 0.0
                })
                break

        if done and state == self.env.goal_state:
            path.append({
                "step": steps,
                "state": list(state),
                "action": -1,
                "action_name": "GOAL",
                "q_values": [10.0]*4,
                "value": 10.0
            })

        return path

    def train(self, num_episodes: int = 500, checkpoint_interval: int = 50) -> Dict[str, Any]:
        """Train the agent for num_episodes and collect metrics."""
        self.episode_rewards.clear()
        self.episode_lengths.clear()
        self.cumulative_rewards.clear()
        self.value_evolution.clear()
        self.target_variances.clear()

        cum_reward = 0.0
        all_targets = []

        for ep in range(1, num_episodes + 1):
            ep_reward, ep_length, targets = self.train_episode()
            cum_reward += ep_reward

            self.episode_rewards.append(float(round(ep_reward, 2)))
            self.episode_lengths.append(int(ep_length))
            self.cumulative_rewards.append(float(round(cum_reward, 2)))
            all_targets.extend(targets)

            # Rolling variance of recent returns (last 20 episodes)
            if len(self.episode_rewards) >= 10:
                recent = self.episode_rewards[-20:]
                self.target_variances.append(float(round(float(np.var(recent)), 3)))
            else:
                self.target_variances.append(float(round(float(np.var(self.episode_rewards)), 3)))

            # Save checkpoint
            if ep == 1 or ep % checkpoint_interval == 0 or ep == num_episodes:
                self.value_evolution.append({
                    "episode": ep,
                    "value_function": self.get_value_function(),
                    "policy_grid": self.get_policy_grid(),
                    "mean_reward": float(round(np.mean(self.episode_rewards[-50:]), 2))
                })

        # Calculate convergence step (episode where rolling average first stays >= -10)
        window = 10
        rolling_rewards = [
            float(np.mean(self.episode_rewards[max(0, i-window+1):i+1]))
            for i in range(len(self.episode_rewards))
        ]
        convergence_ep = None
        for i, r in enumerate(rolling_rewards):
            if r >= -5.0 and i > 20:
                convergence_ep = i
                break

        # Final Q-table formatted for JSON
        q_table_serializable = {}
        for r in range(self.size):
            for c in range(self.size):
                state_key = f"{r},{c}"
                q_table_serializable[state_key] = {
                    "UP": float(round(self.q_table[r, c, 0], 3)),
                    "RIGHT": float(round(self.q_table[r, c, 1], 3)),
                    "DOWN": float(round(self.q_table[r, c, 2], 3)),
                    "LEFT": float(round(self.q_table[r, c, 3], 3)),
                    "visits": int(np.sum(self.visit_counts[r, c]))
                }

        optimal_path = self.extract_optimal_path()
        goal_reached = len(optimal_path) > 0 and optimal_path[-1]["action_name"] == "GOAL"

        return {
            "algorithm": "Monte Carlo (First-Visit)",
            "short_name": "MC",
            "hyperparameters": {
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "episodes": num_episodes
            },
            "episode_rewards": self.episode_rewards,
            "rolling_rewards": [float(round(x, 2)) for x in rolling_rewards],
            "episode_lengths": self.episode_lengths,
            "cumulative_rewards": self.cumulative_rewards,
            "target_variances": self.target_variances,
            "value_function": self.get_value_function(),
            "policy_grid": self.get_policy_grid(),
            "value_evolution": self.value_evolution,
            "q_table": q_table_serializable,
            "optimal_path": optimal_path,
            "optimal_path_length": len(optimal_path) - 1 if goal_reached else -1,
            "goal_reached": goal_reached,
            "convergence_episode": convergence_ep if convergence_ep is not None else num_episodes,
            "final_mean_reward": float(round(np.mean(self.episode_rewards[-50:]), 2)),
            "overall_variance": float(round(float(np.var(self.episode_rewards[-100:])), 3))
        }
