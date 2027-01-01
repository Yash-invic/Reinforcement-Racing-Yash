# Problem 001 — Teach the Agent to Escape

**Topics:** Reinforcement Learning · SARSA · Q-Learning  
**Estimated time:** 2–3 hours  
**Language:** Python 3.9+

## 1. Problem statement

You are given a 5×5 grid. An agent starts at the top-left cell `(0, 0)` and must reach the goal at the bottom-right cell `(4, 4)`. Some cells are blocked by walls. Initially, the agent does not know which actions are useful. It must learn by repeatedly moving around the grid and receiving rewards.

Your task is to implement two reinforcement-learning algorithms — **SARSA** and **Q-Learning** — and compare how well they learn to reach the goal.

Think of this as a coding-platform problem: the environment and evaluation utilities are provided; you implement the missing functions.

## 2. Grid, actions and rewards

- Grid size: 5 rows × 5 columns.
- Start: `(0, 0)`.
- Goal: `(4, 4)`.
- Obstacles: `(1, 1)`, `(1, 2)`, `(3, 1)`, `(3, 2)`.
- Actions: `0 = up`, `1 = right`, `2 = down`, `3 = left`.
- Goal reached: `+10` and episode ends.
- Valid non-goal move: `-1`.
- Invalid move (wall or outside grid): `-2`; the agent stays in its current cell.
- Maximum episode length: 60 steps.

An episode ends when the agent reaches the goal or uses all 60 steps.

## 3. What you must implement

Open `assignment.py` and complete these three functions. Do not change the environment, reward rules, evaluation functions or function signatures.

### TODO 1 — `choose_action(q_table, state_index, epsilon)`

Implement **epsilon-greedy action selection**:

1. With probability `epsilon`, explore by selecting a random action.
2. Otherwise, exploit by selecting an action with the largest Q-value in the current state.
3. If multiple actions share the largest Q-value, randomly select among the tied actions.
4. Return an integer from `0` to `3`.

`epsilon` controls exploration. For example, `epsilon = 1.0` means always explore; `epsilon = 0.0` means always exploit.

### TODO 2 — `train_sarsa(...)`

Implement **SARSA**, an on-policy temporal-difference control algorithm. “On-policy” means the algorithm learns the value of the same policy that it uses to choose actions — here, the epsilon-greedy policy.

The Q-table stores the estimated long-term value of taking action `a` in state `s`: `Q(s, a)`. Initially, all values are zero.

For each episode:

1. Reset the environment and obtain the starting state `s`.
2. Choose action `a` using epsilon-greedy.
3. Take action `a`; observe reward `r`, next state `s'`, and whether the episode ended.
4. If the episode ended, use a future value of zero. Otherwise, choose the next action `a'` using epsilon-greedy and use `Q(s', a')` as the next-state value.
5. Update the current Q-value using the SARSA equation below.
6. Move to `(s', a')` and continue until the episode ends.
7. Record the total reward for that episode and decay epsilon, without going below `epsilon_min`.

**SARSA update:**

\[
Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)\right]
\]

For a terminal transition, replace the future-value term `Q(s', a')` with zero. This is important: SARSA uses the value of the *next action actually selected* by the current policy, not necessarily the best possible action.

### TODO 3 — `train_q_learning(...)`

Implement **Q-Learning**, an off-policy temporal-difference control algorithm. “Off-policy” means it learns the value of a greedy target policy while it may behave using an exploratory epsilon-greedy policy.

For each episode:

1. Reset the environment and obtain the starting state.
2. Choose an action using epsilon-greedy.
3. Take the action and observe reward, next state and terminal status.
4. If terminal, use a future value of zero. Otherwise, use the maximum Q-value over all actions in the next state.
5. Update the current Q-value using the Q-Learning equation.
6. Continue until the episode ends.
7. Record total reward and decay epsilon, without going below `epsilon_min`.

**Q-Learning update:**

\[
Q(s,a) <- Q(s,a) + alpha * [r + gamma * \max_{a'}Q(s',a') - Q(s,a)]
\]

Notice the key difference: Q-Learning uses the maximum next-state Q-value, even if the epsilon-greedy behaviour policy would choose a different action. For a terminal transition, the future-value term is zero.

## 4. Parameters

The supplied defaults are a reasonable starting point:

| Parameter | Default | Meaning |
|---|---:|---|
| `episodes` | 1200 | Number of training episodes |
| `alpha` | 0.15 | Learning rate: how much new information changes a Q-value |
| `gamma` | 0.95 | Discount factor: importance of future rewards |
| `epsilon` | 1.0 | Initial probability of exploration |
| `epsilon_min` | 0.03 | Minimum exploration probability |
| `epsilon_decay` | 0.995 | Multiplier applied to epsilon after each episode |

You may experiment with these values after your first working implementation.

## 5. How will your agent be evaluated?

The provided `evaluate_agent()` function runs the learned policy **without exploration** for 200 episodes. It reports:

- **Success rate:** fraction of evaluation episodes that reach the goal. Higher is better.
- **Average steps on success:** average number of moves among successful episodes. Lower is better.
- **Shortest possible path:** shortest route from start to goal, calculated by breadth-first search (BFS) in the provided code.
- **Average reward:** mean total reward over evaluation episodes. Higher is better.
- **Path efficiency:** shortest possible path length divided by the agent's average successful path length, capped at 1. Higher is better.
- **Performance score (0–100):** a compact summary defined as:

\[
100 * (0.70* S + 0.30* S*E )
\]

where `S` is success rate as a number from 0 to 1 and `E` is path efficiency as a number from 0 to 1. Success is weighted more heavily than path length. A failed agent cannot receive a high score just by taking short paths in the few episodes where it succeeds.

The score is a teaching metric for this assignment, not a universal RL benchmark. Compare the individual metrics too; do not report only the score.

## 6. Visualisations included

Once your functions are implemented, running the program displays:

1. The original grid with start, goal and walls.
2. A learning curve comparing the 50-episode moving-average reward for SARSA and Q-Learning.
3. The final greedy path learned by SARSA.
4. The final greedy path learned by Q-Learning.

The path plots show the policy after training, with exploration turned off.

## 7. Setup and run

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run:

```bash
python assignment.py
```

At first, the program will tell you which functions are not implemented. Complete all three TODOs and run it again to see the plots and evaluation metrics.

## 8. Constraints and submission checklist

- Use Python and NumPy; do not use an RL library to implement SARSA or Q-Learning.
- Keep the supplied function names and parameters unchanged.
- Return a Q-table of shape `(25, 4)` and a list of per-episode rewards from each training function.
- Use the supplied `GridWorld` environment and reward scheme.
- Submit your completed `assignment.py` and a short `observations.md` file.
- In `observations.md`, include both algorithms' evaluation metrics, one screenshot of the learning curve, and 5–8 sentences comparing their behaviour.

### Suggested experiments (optional)

1. What happens when epsilon decays much faster?
2. What happens when the learning rate is increased or decreased?
3. Do SARSA and Q-Learning achieve the same success rate?
4. Run each algorithm with at least three different random seeds. Are the results consistent?

## 9. Hints 

- Convert a grid coordinate to a Q-table row using the supplied `env.state_index(state)` method.
- The Q-table has one row per grid cell and four columns, one per action.
- Keep track of the total reward within each episode.
- Be careful to handle terminal states separately: there is no future reward after an episode ends.
- SARSA must select the next action before computing its update. Q-Learning does not need to select the next action to compute its target.

Good luck — teach your agent to escape!
