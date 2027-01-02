# Problem 001 — Observations

**Name:** Fulsundar Yash Shrikant
**Date:** 03/01/2027

## Evaluation results

| Metric | SARSA | Q-Learning |
|---|---:|---:|
| Success rate | 100.0% | 100.0% |
| Average steps on success | 8.0 | 8.0 |
| Shortest possible path | 8 | 8 |
| Average reward | 3 | 3 |
| Path efficiency | 100.0% | 100.0% |
| Performance score / 100 | 100.0/100 | 100.0/100 |

## Observations (5–8 sentences)

1. Which algorithm learned more reliably? What evidence supports this?
   It can be seen that both algorithms are equally reliable. This can be seen from the reached goal in all the 200 evaluation runs.
2. Which algorithm found the shorter successful paths?
   Neither algorithm found a shorter path than the other. Both finally got to the final 8 step and the same shortest path.
3. What happened as epsilon decreased?
   As the epsilon decreased, we see that the agent explored less and used more of what it had learned. Thus, the average training reward increased from about -34 (first 100) to about 2.7 (last 100).
4. Did changing alpha, gamma or epsilon decay affect the results?
    Changing the alpha and the gamma did not change the final path. But, a faster epsilon decay learned much quicker, while a slower still explores at the end.
5. Were results consistent across different random seeds?
   Yes, the results are consistent across seeds 0, 1, 2 with the same success rate and path length.
6. Write in your own words : difference between Q learning and SARSA, and which is better in what kind of situation?
   We see that the SARSA is on-policy as updates happen by using the action that it actually taken next. On the other hand, in Q-learning is off-policy as we use the best next action even when we are not taking that action. SARSA will be better when the mistakes during the training are expensive, eg. like a robot moving near a cliff. Q-learning will be better when the mistakes are inexpensive, eg. in a simulator where we want the best final policy.

## Screenshot

Paste your learning-curve screenshot here.
![Learning Curve](curve.png)
