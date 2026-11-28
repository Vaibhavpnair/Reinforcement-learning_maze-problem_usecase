"""
Comparative Analysis Utilities: Monte Carlo vs Bootstrapping (TD)
Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets
Student Register No: RA2311026010088
"""

import numpy as np
from typing import Dict, Any, List
from environment import GridWorld
from monte_carlo import MonteCarloAgent
from td_learning import TDLearningAgent

def run_comparison(
    episodes: int = 500,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon: float = 0.1,
    seed: int = 42,
    algorithm: str = "both"
) -> Dict[str, Any]:
    """
    Run comparative experiments between Monte Carlo and TD(0) Bootstrapping.
    
    Returns structured JSON-compatible dictionary with:
    - Environment metadata
    - Per-episode training trajectories for both agents
    - Value function matrices and policy arrows
    - Key state Q-value distributions
    - Comparative summary statistics (convergence, variance, efficiency)
    """
    env_mc = GridWorld(size=5, max_steps=150)
    env_td = GridWorld(size=5, max_steps=150)

    mc_results = None
    td_results = None

    if algorithm in ["both", "mc"]:
        mc_agent = MonteCarloAgent(
            env=env_mc,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            seed=seed
        )
        mc_results = mc_agent.train(num_episodes=episodes, checkpoint_interval=max(10, episodes // 10))

    if algorithm in ["both", "td"]:
        td_agent = TDLearningAgent(
            env=env_td,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            seed=seed
        )
        td_results = td_agent.train(num_episodes=episodes, checkpoint_interval=max(10, episodes // 10))

    # Selected key states to compare detailed Q-values:
    # (0,0) - Start state
    # (0,1) - Right of start, above obstacle (1,1)
    # (1,0) - Below start, left of obstacle (1,1)
    # (2,1) - Surrounded by obstacles at (1,1), (2,2), (3,1)
    # (3,2) - Critical transit bottleneck between obstacles
    # (4,3) - Direct neighbor to Goal (4,4)
    key_states = [(0, 0), (0, 1), (1, 0), (2, 1), (3, 2), (4, 3)]
    key_states_comparison = []

    for r, c in key_states:
        state_key = f"{r},{c}"
        mc_q = mc_results["q_table"].get(state_key, {}) if mc_results else {}
        td_q = td_results["q_table"].get(state_key, {}) if td_results else {}

        key_states_comparison.append({
            "state": [r, c],
            "label": f"State ({r},{c})",
            "mc_q": {a: mc_q.get(a, 0.0) for a in ["UP", "RIGHT", "DOWN", "LEFT"]},
            "td_q": {a: td_q.get(a, 0.0) for a in ["UP", "RIGHT", "DOWN", "LEFT"]}
        })

    # Comparative analysis synthesis
    comparison_summary = {}
    if mc_results and td_results:
        # Steps to convergence
        mc_conv = mc_results["convergence_episode"]
        td_conv = td_results["convergence_episode"]

        # Variances
        mc_var = mc_results["overall_variance"]
        td_var = td_results["overall_variance"]

        # Final average rewards
        mc_rew = mc_results["final_mean_reward"]
        td_rew = td_results["final_mean_reward"]

        # Optimal path lengths
        mc_path_len = mc_results["optimal_path_length"]
        td_path_len = td_results["optimal_path_length"]

        # Theoretical verification metrics
        variance_ratio = float(round(mc_var / max(td_var, 1e-4), 2))
        convergence_winner = "TD Bootstrapping" if td_conv <= mc_conv else "Monte Carlo"
        variance_winner = "TD Bootstrapping (Lower Variance)" if td_var < mc_var else "Monte Carlo"

        comparison_summary = {
            "convergence_winner": convergence_winner,
            "variance_winner": variance_winner,
            "variance_ratio": variance_ratio,
            "mc_metrics": {
                "convergence_episode": mc_conv,
                "overall_variance": mc_var,
                "final_mean_reward": mc_rew,
                "optimal_path_length": mc_path_len,
                "goal_reached": mc_results["goal_reached"]
            },
            "td_metrics": {
                "convergence_episode": td_conv,
                "overall_variance": td_var,
                "final_mean_reward": td_rew,
                "optimal_path_length": td_path_len,
                "goal_reached": td_results["goal_reached"]
            },
            "theoretical_insights": [
                {
                    "aspect": "Target Formulation",
                    "mc": "G_t (Sum of discounted rewards until episode termination)",
                    "td": "R_{t+1} + gamma * Q(S_{t+1}, A_{t+1}) (Immediate reward + bootstrapped next estimate)"
                },
                {
                    "aspect": "Update Frequency",
                    "mc": "Offline / Episodic (waits for episode completion)",
                    "td": "Online / Step-by-step (updates every single action)"
                },
                {
                    "aspect": "Bias & Variance",
                    "mc": "Zero Bias, High Variance (full trajectory stochasticity)",
                    "td": "Low Variance, Initial Bias (due to starting Q-values)"
                },
                {
                    "aspect": "GridWorld Adaptation",
                    "mc": "Slow to propagate obstacle penalties until random walk finds goal",
                    "td": "Instantly propagates -5 obstacle / -1 step penalty backwards to neighboring cells"
                }
            ]
        }

    return {
        "status": "success",
        "environment": env_mc.to_dict(),
        "episodes_requested": episodes,
        "algorithm": algorithm,
        "mc": mc_results,
        "td": td_results,
        "key_states_comparison": key_states_comparison,
        "comparison_summary": comparison_summary
    }

def simulate_single_episode(algorithm: str, episodes_trained: int = 500, seed: int = 42) -> Dict[str, Any]:
    """
    Train agent on-the-fly or simulate policy to return real-time step trajectory.
    """
    env = GridWorld(size=5, max_steps=50)
    if algorithm.lower() == "mc":
        agent = MonteCarloAgent(env=env, seed=seed)
        agent.train(num_episodes=episodes_trained)
        path = agent.extract_optimal_path()
        return {"algorithm": "Monte Carlo", "path": path}
    else:
        agent = TDLearningAgent(env=env, seed=seed)
        agent.train(num_episodes=episodes_trained)
        path = agent.extract_optimal_path()
        return {"algorithm": "TD Bootstrapping", "path": path}
