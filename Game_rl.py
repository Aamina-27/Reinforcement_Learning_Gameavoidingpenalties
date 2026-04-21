"""
Reinforcement Learning — Grid World Game
=========================================
A 6x6 grid where an agent learns to reach the GOAL (+10) while
avoiding TRAPs (-5) and collecting BONUSES (+3).

Algorithm: Q-Learning (off-policy TD control)
Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]
"""

import numpy as np
import time
from collections import defaultdict

# ─── Grid World Definition ────────────────────────────────────────────────────

# Cell types
EMPTY = 0
GOAL  = 1
TRAP  = 2
BONUS = 3
WALL  = 4

# 6×6 grid  (matches the interactive widget)
GRID = np.array([
    [0, 0, 0, 0, 4, 0],
    [0, 4, 0, 2, 0, 0],
    [0, 4, 0, 0, 4, 0],
    [2, 0, 4, 3, 0, 2],
    [0, 0, 0, 0, 4, 0],
    [0, 2, 0, 0, 0, 1],
], dtype=int)

ROWS, COLS = GRID.shape
START = (0, 0)

# Rewards for landing on each cell type
CELL_REWARD = {
    GOAL:  +10.0,
    TRAP:   -5.0,
    BONUS:  +3.0,
    EMPTY:  -0.1,   # small step cost encourages shorter paths
    WALL:   -1.0,   # bumping a wall penalty (agent stays in place)
}

# Actions: right, left, down, up
ACTIONS  = [(0, 1), (0, -1), (1, 0), (-1, 0)]
ANAMES   = ["right", "left", "down", "up"]
N_ACTIONS = len(ACTIONS)

SYMBOLS = {EMPTY: ".", GOAL: "G", TRAP: "T", BONUS: "B", WALL: "#"}


# ─── Environment ──────────────────────────────────────────────────────────────

class GridWorld:
    def __init__(self, grid=GRID, start=START, max_steps=80):
        self.grid      = grid
        self.start     = start
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.pos   = list(self.start)
        self.steps = 0
        self.total_reward = 0.0
        return tuple(self.pos)

    def step(self, action):
        dr, dc = ACTIONS[action]
        r, c   = self.pos
        nr, nc = r + dr, c + dc

        # Out-of-bounds or wall → stay, pay wall penalty
        if not (0 <= nr < ROWS and 0 <= nc < COLS) or self.grid[nr, nc] == WALL:
            nr, nc = r, c
            reward = CELL_REWARD[WALL]
        else:
            reward = CELL_REWARD.get(self.grid[nr, nc], -0.1)

        self.pos    = [nr, nc]
        self.steps += 1
        self.total_reward += reward

        cell = self.grid[nr, nc]
        done = cell in (GOAL, TRAP) or self.steps >= self.max_steps

        return (nr, nc), reward, done, {"cell": cell}

    def render(self, q_table=None, agent_pos=None):
        """Print the grid, optionally showing best actions from Q-table."""
        pos = tuple(agent_pos) if agent_pos else tuple(self.pos)
        arrow = {0: "→", 1: "←", 2: "↓", 3: "↑"}

        print("  " + " ".join(str(c) for c in range(COLS)))
        for r in range(ROWS):
            row = f"{r} "
            for c in range(COLS):
                if (r, c) == pos:
                    row += "A "
                elif self.grid[r, c] != EMPTY:
                    row += SYMBOLS[self.grid[r, c]] + " "
                elif q_table is not None:
                    best = np.argmax([q_table[(r, c, a)] for a in range(N_ACTIONS)])
                    row += arrow[best] + " "
                else:
                    row += ". "
            print(row)
        print()


# ─── Q-Learning Agent ─────────────────────────────────────────────────────────

class QLearningAgent:
    """
    Tabular Q-Learning with ε-greedy exploration.

    Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]
    """

    def __init__(self, alpha=0.3, gamma=0.9, epsilon_start=1.0,
                 epsilon_end=0.05, epsilon_decay=200):
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon_start
        self.epsilon_end   = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.q             = defaultdict(float)   # Q(s,a) → 0 by default
        self.episode       = 0

    def _key(self, state, action):
        return (*state, action)

    def get_q(self, state, action):
        return self.q[self._key(state, action)]

    def best_action(self, state):
        qs = [self.get_q(state, a) for a in range(N_ACTIONS)]
        return int(np.argmax(qs))

    def choose_action(self, state, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return np.random.randint(N_ACTIONS)
        return self.best_action(state)

    def update(self, state, action, reward, next_state, done):
        old  = self.get_q(state, action)
        next_max = 0.0 if done else max(self.get_q(next_state, a) for a in range(N_ACTIONS))
        target = reward + self.gamma * next_max
        self.q[self._key(state, action)] = old + self.alpha * (target - old)

    def decay_epsilon(self):
        self.episode += 1
        self.epsilon = max(
            self.epsilon_end,
            1.0 - self.episode / self.epsilon_decay
        )

    def q_as_array(self):
        """Return Q-values as a (ROWS, COLS, N_ACTIONS) numpy array."""
        arr = np.zeros((ROWS, COLS, N_ACTIONS))
        for r in range(ROWS):
            for c in range(COLS):
                for a in range(N_ACTIONS):
                    arr[r, c, a] = self.get_q((r, c), a)
        return arr


# ─── Training Loop ────────────────────────────────────────────────────────────

def train(n_episodes=500, alpha=0.3, gamma=0.9, verbose=True, render_every=100):
    env   = GridWorld()
    agent = QLearningAgent(alpha=alpha, gamma=gamma)

    history = []   # (episode, total_reward, steps, reached_goal, epsilon)
    wins = 0

    if verbose:
        print("=" * 60)
        print("  Q-Learning — Grid World")
        print(f"  Grid: {ROWS}×{COLS}  |  Episodes: {n_episodes}")
        print(f"  α={alpha}  γ={gamma}")
        print("=" * 60)

    for ep in range(1, n_episodes + 1):
        state = env.reset()
        done  = False

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state

        reached_goal = info["cell"] == GOAL
        if reached_goal:
            wins += 1

        agent.decay_epsilon()
        history.append((ep, env.total_reward, env.steps, reached_goal, agent.epsilon))

        if verbose and ep % render_every == 0:
            recent = history[-render_every:]
            avg_r  = np.mean([h[1] for h in recent])
            win_r  = sum(h[3] for h in recent) / render_every * 100
            print(f"  Ep {ep:4d} | avg reward: {avg_r:6.2f} | "
                  f"win rate: {win_r:.0f}% | ε: {agent.epsilon:.3f}")

    if verbose:
        print(f"\n  Finished. Total wins: {wins}/{n_episodes} "
              f"({wins/n_episodes*100:.1f}%)")
        print("\n  Learned policy (best action per cell):")
        env.reset()
        env.render(q_table={(r, c, a): agent.get_q((r, c), a)
                             for r in range(ROWS) for c in range(COLS)
                             for a in range(N_ACTIONS)},
                   agent_pos=START)

    return agent, history


# ─── Demo: run greedy policy ──────────────────────────────────────────────────

def run_greedy(agent, max_steps=40, verbose=True):
    env   = GridWorld(max_steps=max_steps)
    state = env.reset()
    path  = [tuple(env.pos)]
    done  = False

    if verbose:
        print("─" * 40)
        print("  Greedy rollout from start:")

    while not done:
        action = agent.choose_action(state, greedy=True)
        next_state, reward, done, info = env.step(action)
        path.append(tuple(env.pos))
        if verbose:
            print(f"    {ANAMES[action]:<6} → {tuple(env.pos)}  "
                  f"reward={reward:+.1f}  cell={SYMBOLS[info['cell']]}")
        state = next_state

    outcome = "GOAL reached!" if info["cell"] == GOAL else \
              "TRAP hit!" if info["cell"] == TRAP else "timed out"
    if verbose:
        print(f"\n  Outcome: {outcome}  |  total reward: {env.total_reward:.1f}  "
              f"|  steps: {env.steps}")
    return path, env.total_reward


# ─── Q-value heatmap (ASCII) ──────────────────────────────────────────────────

def print_value_heatmap(agent):
    print("\n  State-value heatmap  V(s) = max_a Q(s,a):")
    print("  " + "─" * (COLS * 7))
    for r in range(ROWS):
        row = "  "
        for c in range(COLS):
            if GRID[r, c] == WALL:
                row += " ##### "
            else:
                v = max(agent.get_q((r, c), a) for a in range(N_ACTIONS))
                row += f"{v:+6.2f} "
        print(row)
    print("  " + "─" * (COLS * 7))


# ─── Hyperparameter sweep ─────────────────────────────────────────────────────

def hyperparameter_sweep():
    print("\n" + "=" * 60)
    print("  Hyperparameter sweep (200 episodes each)")
    print("=" * 60)
    print(f"  {'alpha':<8} {'gamma':<8} {'avg_reward':<14} {'win_rate':<10}")
    print("  " + "-" * 44)

    best = None
    for alpha in [0.1, 0.3, 0.5]:
        for gamma in [0.8, 0.9, 0.99]:
            _, hist = train(n_episodes=200, alpha=alpha, gamma=gamma, verbose=False)
            last50  = hist[-50:]
            avg_r   = np.mean([h[1] for h in last50])
            win_rate = sum(h[3] for h in last50) / 50 * 100
            print(f"  {alpha:<8.1f} {gamma:<8.2f} {avg_r:<14.2f} {win_rate:.0f}%")
            if best is None or avg_r > best[2]:
                best = (alpha, gamma, avg_r, win_rate)

    print(f"\n  Best: alpha={best[0]}  gamma={best[1]}  "
          f"avg_reward={best[2]:.2f}  win_rate={best[3]:.0f}%")
    return best


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    np.random.seed(42)

    agent, history = train(n_episodes=500, alpha=0.3, gamma=0.9,
                           verbose=True, render_every=100)

    print_value_heatmap(agent)
    run_greedy(agent)

    best = hyperparameter_sweep()
    print(f"\n  Re-training with best hyperparameters …")
    agent2, _ = train(n_episodes=500, alpha=best[0], gamma=best[1],
                      verbose=False)
    run_greedy(agent2)


if __name__ == "__main__":
    main()