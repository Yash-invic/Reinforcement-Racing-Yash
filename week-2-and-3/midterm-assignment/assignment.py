"""Problem 001: Teach the Agent to Escape

Complete the TODOs in choose_action, train_sarsa, and train_q_learning.
Run: python assignment.py
"""
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Actions: 0=up, 1=right, 2=down, 3=left
ACTIONS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
ACTION_NAMES = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT"}


class GridWorld:
    """A small deterministic grid environment."""
    def __init__(self):
        self.rows = 5
        self.cols = 5
        self.start = (0, 0)
        self.goal = (4, 4)
        self.obstacles = {(1, 1), (1, 2), (3, 1), (3, 2)}
        self.max_steps = 60
        self.state = self.start
        self.steps = 0

    def reset(self):
        self.state = self.start
        self.steps = 0
        return self.state

    def step(self, action):
        """Return (next_state, reward, done). Invalid moves leave the agent in place."""
        dr, dc = ACTIONS[action]
        candidate = (self.state[0] + dr, self.state[1] + dc)
        valid = (0 <= candidate[0] < self.rows and
                 0 <= candidate[1] < self.cols and
                 candidate not in self.obstacles)
        if valid:
            self.state = candidate
        self.steps += 1

        if self.state == self.goal:
            return self.state, 10.0, True
        if not valid:
            return self.state, -2.0, self.steps >= self.max_steps
        return self.state, -1.0, self.steps >= self.max_steps

    def state_index(self, state):
        return state[0] * self.cols + state[1]

    def render(self, path=None, title="Grid World"):
        """Draw the grid; path is an optional list of (row, col) states."""
        grid = np.zeros((self.rows, self.cols))
        for r, c in self.obstacles:
            grid[r, c] = 1
        grid[self.goal] = 2
        if path:
            for r, c in path:
                if (r, c) not in (self.start, self.goal) and (r, c) not in self.obstacles:
                    grid[r, c] = 3
        cmap = ListedColormap(["#f4f6f8", "#303846", "#5abf90", "#a9d8f5"])
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=3)
        ax.set_xticks(np.arange(-.5, self.cols, 1), minor=True)
        ax.set_yticks(np.arange(-.5, self.rows, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.set_xticks(range(self.cols))
        ax.set_yticks(range(self.rows))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.text(0, 0, "START", ha="center", va="center", fontsize=8, weight="bold")
        ax.text(4, 4, "GOAL", ha="center", va="center", fontsize=8, weight="bold")
        for r, c in self.obstacles:
            ax.text(c, r, "WALL", ha="center", va="center", color="white", fontsize=7)
        if path:
            coords = [(c, r) for r, c in path]
            ax.plot([p[0] for p in coords], [p[1] for p in coords], "o-", color="#1769aa", linewidth=2)
        ax.set_title(title)
        plt.tight_layout()
        plt.show()


def choose_action(q_table, state_index, epsilon):
    """TODO 1: Implement epsilon-greedy action selection.

    With probability epsilon, choose a random action (exploration).
    Otherwise choose an action with the highest Q-value (exploitation).
    If multiple actions tie for the maximum, randomly choose among them.
    Return an integer action in {0, 1, 2, 3}.
    """
    # raise NotImplementedError("Implement epsilon-greedy action selection")
    #explore
    if np.random.rand() < epsilon:
      return int(np.random.randint(4))
    # exploit and breaking ties randomly
    values = q_table[state_index]
    best_actions = np.flatnonzero(values == np.max(values))
    return int(np.random.choice(best_actions))


def train_sarsa(env, episodes=1200, alpha=0.15, gamma=0.95,
                epsilon=1.0, epsilon_min=0.03, epsilon_decay=0.995):
    """TODO 2: Implement SARSA (on-policy TD control).

    Return:
        q_table: NumPy array with shape (25, 4)
        episode_rewards: list containing one total reward per episode

    Required update:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma*Q(s',a') - Q(s,a)]

    Important: choose a' using the current epsilon-greedy policy, then use
    that SAME a' in the update and as the next action.
    For a terminal transition, use 0 instead of gamma*Q(s',a').
    Decay epsilon after each episode, but do not let it fall below epsilon_min.
    """
    q_table = np.zeros((env.rows * env.cols, 4), dtype=float)
    episode_rewards = []
    # TODO: implement the training loop described in the README.
    # raise NotImplementedError("Implement SARSA training")
    for episode in range(episodes):
      st = env.state_index(env.reset())
      ac = choose_action(q_table, st, epsilon)
      total_reward = 0.0
      done = False

      while not done:
        next_state, reward, done = env.step(ac)
        st_next = env.state_index(next_state)
        total_reward += reward

        if done:
          ac_next = None
          target = reward
        else:
          ac_next = choose_action(q_table, st_next, epsilon)
          target = reward + gamma*q_table[st_next, ac_next]

        q_table[st, ac] += alpha * (target - q_table[st, ac])
        st, ac = st_next, ac_next

      episode_rewards.append(total_reward)
      epsilon = max(epsilon_min, epsilon * epsilon_decay)
    return q_table, episode_rewards


def train_q_learning(env, episodes=1200, alpha=0.15, gamma=0.95,
                     epsilon=1.0, epsilon_min=0.03, epsilon_decay=0.995):
    """TODO 3: Implement Q-Learning (off-policy TD control).

    Return:
        q_table: NumPy array with shape (25, 4)
        episode_rewards: list containing one total reward per episode

    Required update:
        Q(s,a) <- Q(s,a) + alpha * [r + gamma*max_a' Q(s',a') - Q(s,a)]

    Use 0 as the future-value term for terminal transitions.
    Action selection during training should still be epsilon-greedy.
    Decay epsilon after each episode, but do not let it fall below epsilon_min.
    """
    q_table = np.zeros((env.rows * env.cols, 4), dtype=float)
    episode_rewards = []
    # TODO: implement the training loop described in the README.
    # raise NotImplementedError("Implement Q-Learning training")
    for episode in range(episodes):
      st = env.state_index(env.reset())
      total_reward = 0.0
      done = False

      while not done:
        ac = choose_action(q_table, st, epsilon)
        next_state, reward, done = env.step(ac)
        s_next = env.state_index(next_state)
        total_reward += reward

        if done:
          target = reward
        else:
          target = reward + gamma * np.max(q_table[s_next])

        q_table[st, ac] += alpha * (target - q_table[st, ac])
        st = s_next

      episode_rewards.append(total_reward)
      epsilon = max(epsilon_min, epsilon * epsilon_decay)
    return q_table, episode_rewards


def greedy_action(q_table, env, state):
    """Choose the best learned action without exploration."""
    values = q_table[env.state_index(state)]
    best = np.flatnonzero(values == np.max(values))
    return int(np.random.choice(best))


def evaluate_agent(env, q_table, runs=200):
    """Evaluate a learned policy without exploration and report quality metrics."""
    successes, steps_used, rewards = 0, [], []
    for _ in range(runs):
        state = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            action = greedy_action(q_table, env, state)
            state, reward, done = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
        if state == env.goal:
            successes += 1
            steps_used.append(env.steps)

    success_rate = successes / runs
    shortest = shortest_path_length(env)
    avg_steps = float(np.mean(steps_used)) if steps_used else float("inf")
    # Efficiency is 1 for shortest-path successful episodes and falls as paths get longer.
    efficiency = (min(1.0, shortest / avg_steps) if np.isfinite(avg_steps) else 0.0)
    # Transparent 0-100 score: 70% success rate + 30% path efficiency.
    performance_score = 100 * (0.70 * success_rate + 0.30 * success_rate * efficiency)
    return {
        "success_rate": success_rate,
        "average_steps_when_successful": avg_steps,
        "shortest_possible_steps": shortest,
        "average_reward": float(np.mean(rewards)),
        "path_efficiency": efficiency,
        "performance_score": performance_score,
    }


def shortest_path_length(env):
    queue = deque([(env.start, 0)])
    visited = {env.start}
    while queue:
        state, distance = queue.popleft()
        if state == env.goal:
            return distance
        for dr, dc in ACTIONS.values():
            nxt = (state[0] + dr, state[1] + dc)
            if (0 <= nxt[0] < env.rows and 0 <= nxt[1] < env.cols and
                    nxt not in env.obstacles and nxt not in visited):
                visited.add(nxt)
                queue.append((nxt, distance + 1))
    return float("inf")


def get_greedy_path(env, q_table, max_steps=60):
    state = env.reset()
    path = [state]
    seen = set()
    for _ in range(max_steps):
        key = (state, tuple(q_table[env.state_index(state)]))
        if key in seen:
            break
        seen.add(key)
        action = greedy_action(q_table, env, state)
        state, _, done = env.step(action)
        path.append(state)
        if done:
            break
    return path


def plot_training_curves(sarsa_rewards, q_rewards):
    window = 50
    def moving_average(values):
        return np.convolve(values, np.ones(window) / window, mode="valid")
    plt.figure(figsize=(9, 4.5))
    plt.plot(moving_average(sarsa_rewards), label="SARSA", linewidth=2)
    plt.plot(moving_average(q_rewards), label="Q-Learning", linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel(f"Moving average reward ({window}-episode window)")
    plt.title("Learning progress")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def print_metrics(name, metrics):
    print(f"\n{name} evaluation ({int(metrics['success_rate'] * 200)} / 200 successful runs)")
    print(f"  Success rate:                 {metrics['success_rate']:.1%}")
    print(f"  Average steps on success:     {metrics['average_steps_when_successful']:.2f}")
    print(f"  Shortest possible path:       {metrics['shortest_possible_steps']}")
    print(f"  Average reward:               {metrics['average_reward']:.2f}")
    print(f"  Path efficiency:              {metrics['path_efficiency']:.1%}")
    print(f"  Performance score:            {metrics['performance_score']:.1f}/100")


def main():
    env = GridWorld()
    print("Problem 001 — Teach the Agent to Escape")
    print("Complete the three TODO functions, then run this file again.\n")
    env.render(title="The 5×5 Grid World")
    try:
        sarsa_q, sarsa_rewards = train_sarsa(GridWorld())
        qlearn_q, qlearn_rewards = train_q_learning(GridWorld())
    except NotImplementedError as exc:
        print(f"Not implemented yet: {exc}")
        return

    plot_training_curves(sarsa_rewards, qlearn_rewards)
    sarsa_metrics = evaluate_agent(GridWorld(), sarsa_q)
    q_metrics = evaluate_agent(GridWorld(), qlearn_q)
    print_metrics("SARSA", sarsa_metrics)
    print_metrics("Q-Learning", q_metrics)
    GridWorld().render(get_greedy_path(GridWorld(), sarsa_q), "SARSA learned path")
    GridWorld().render(get_greedy_path(GridWorld(), qlearn_q), "Q-Learning learned path")


if __name__ == "__main__":
    main()
