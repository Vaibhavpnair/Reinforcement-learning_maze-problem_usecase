"""
Flask API Server for RL Bootstrapping vs Monte Carlo Comparison
Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets
Student Register No: RA2311026010088
"""

import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from comparison import run_comparison, simulate_single_episode
from environment import GridWorld

# Determine base paths
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR)
CORS(app)

@app.route("/")
def index():
    """Serve frontend index.html."""
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.route("/<path:path>")
def static_proxy(path):
    """Serve frontend static assets (CSS, JS)."""
    return send_from_directory(FRONTEND_DIR, path)

@app.route("/api/status", methods=["GET"])
def status():
    """Health check endpoint."""
    return jsonify({
        "status": "online",
        "service": "RL Bootstrapping vs Monte Carlo Target Comparator",
        "student_id": "RA2311026010088",
        "topic": "Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets",
        "environment": "5x5 GridWorld Navigation",
        "version": "1.0.0"
    })

@app.route("/api/grid", methods=["GET"])
def get_grid_config():
    """Get grid dimensions, start, goal, and obstacles."""
    env = GridWorld(size=5)
    return jsonify(env.to_dict())

@app.route("/api/train", methods=["POST"])
def train():
    """
    Run training for Monte Carlo, TD(0) Bootstrapping, or both.
    Request JSON:
    {
        "episodes": 500,
        "algorithm": "both" | "mc" | "td",
        "alpha": 0.1,
        "gamma": 0.95,
        "epsilon": 0.1,
        "seed": 42
    }
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        
        episodes = int(data.get("episodes", 500))
        algorithm = str(data.get("algorithm", "both")).lower()
        alpha = float(data.get("alpha", 0.1))
        gamma = float(data.get("gamma", 0.95))
        epsilon = float(data.get("epsilon", 0.1))
        seed = int(data.get("seed", 42))

        # Range bounds validation
        episodes = max(20, min(episodes, 3000))
        alpha = max(0.01, min(alpha, 1.0))
        gamma = max(0.5, min(gamma, 1.0))
        epsilon = max(0.0, min(epsilon, 1.0))

        if algorithm not in ["both", "mc", "td"]:
            algorithm = "both"

        results = run_comparison(
            episodes=episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            seed=seed,
            algorithm=algorithm
        )

        return jsonify(results)
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/api/simulate", methods=["POST"])
def simulate():
    """
    Simulate one episode path using a trained agent policy.
    Request JSON:
    {
        "algorithm": "mc" | "td",
        "episodes_trained": 500,
        "seed": 42
    }
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        algorithm = str(data.get("algorithm", "td")).lower()
        episodes_trained = int(data.get("episodes_trained", 500))
        seed = int(data.get("seed", 42))

        episodes_trained = max(20, min(episodes_trained, 2000))
        if algorithm not in ["mc", "td"]:
            algorithm = "td"

        result = simulate_single_episode(
            algorithm=algorithm,
            episodes_trained=episodes_trained,
            seed=seed
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Starting RL Bootstrapping vs Monte Carlo Server on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
