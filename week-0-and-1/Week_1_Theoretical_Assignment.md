# WiDS'26 · Reinforcement Racing

## Week 1 --- Theoretical Assignment: Thinking in Reinforcement Learning

**Submission mode:** Handwritten solutions\
**Deadline:** 24 December 2026, EOD\
**Coverage:** Week 1 --- Introduction to Reinforcement Learning

------------------------------------------------------------------------

## Instructions

1.  **Write every solution by hand.** Submit clear scanned pdf of your work.
2.  **Use precise mathematical notation.** Define every symbol before
    using it. Distinguish carefully between a state (s), an action (a),
    a reward (R_t), a return (G_t), a transition probability (P(s->s' ,a)), and an expected reward.
3.  **State assumptions explicitly.** If a scenario leaves something
    unspecified, make a reasonable assumption and write it down.
4.  **No AI-generated solutions.** This is an individual reasoning
    exercise. You may refer to the Week 1 content PDF, your own notes,
    and the definitions and equations in the material. 
5.  The stories are there to give each problem context. The mathematical
    formulation and reasoning are what will be assessed.

**Notation convention:** Unless a question specifies otherwise, use
(t=0,1,2,\\ldots), let (S_t) denote the state at time (t), (A_t) the
action, and (R\_{t+1}) the reward received after taking (A_t).

------------------------------------------------------------------------

# Problem 1 --- The Rookie Driver's First Race

*From learning paradigms to the agent--environment loop*

A racing team has recruited a rookie driver for a simulator programme.
The team has three possible ways to train its software:

-   **Programme A:** It collects thousands of driving snapshots, each
    labelled by an expert with the steering and throttle command that
    should be applied.
-   **Programme B:** It collects driving telemetry without labels and
    tries to discover groups of similar driving situations.
-   **Programme C:** It lets a driver-controller interact with the
    simulator. After each decision, the simulator returns a numerical
    score based on progress, speed, collisions, and track limits. No one
    supplies the "correct" action.

The team eventually chooses Programme C. Its first training run begins
at the starting grid. The controller observes the car, chooses an
action, and receives feedback from the simulator.

### Questions

**(a)** Identify the learning paradigm represented by each of Programmes
A, B, and C. For each one, state: - what kind of data or feedback is
available; - what the learning system is trying to achieve; and - why
Programme C is not simply supervised learning with a different label.

**(b)** Explain, using this racing scenario, why reinforcement learning
is a natural fit when: 1. the correct action is not known in advance; 2.
an action changes the situations encountered later; 3. a consequence may
be delayed; and 4. optimising a score may lead to behaviour that does
not merely imitate an expert.

Your answer should connect each point to a concrete racing example.

**(c)** Formalise the simulator interaction as an agent--environment
loop. Identify the **agent** and the **environment**, and define the
roles of: \[
S_t,`\quad `{=tex}A_t,`\quad `{=tex}R\_{t+1},`\quad `{=tex}S\_{t+1}. \]
Write the sequence of events in one time step and write a trajectory
containing at least three action--reward transitions, using the notation
from the notes.

**(d)** The team proposes the following reward design: - (+2) for
passing a checkpoint; - (-0.2) for every time step; - (-8) for leaving
the track.

Explain what the reward communicates to the agent, and what it does
**not** directly tell the agent. Discuss one possible unintended
consequence of this reward design that the team should watch for.

**(e)** The simulator can be configured in two ways: - a race attempt
ends when the car crashes or completes the lap, after which the
simulator resets; - a continuously running vehicle controller operates
without a natural terminal event.

Classify these as **episodic** and **continuing** tasks respectively.
Explain the role of the discount factor in the continuing setting.

------------------------------------------------------------------------

# Problem 2 --- The City That Never Sleeps

*Modelling a complex sequential decision problem as an MDP*

At midnight, the city of Meridian launches an autonomous traffic-control
system. The controller must manage a busy intersection near a hospital.
Every few seconds it can change the traffic lights. Ambulances may
arrive unexpectedly, pedestrian demand fluctuates, and queues build up
differently depending on earlier decisions.

The city wants the controller to reduce delays without allowing
dangerous situations. It does not provide a fixed list of correct light
settings. Instead, the controller must learn through interaction with a
simulated city.

Your task is to turn this story into a mathematical
reinforcement-learning problem.

### Questions

**(a)** Identify the agent and environment. Propose a state space
(`\mathcal `{=tex}S) by specifying a state representation that contains
the information you believe is needed to make a decision. Your
representation should account for at least: - traffic queues or
congestion; - the current signal configuration or phase; - pedestrian
demand; and - whether an emergency vehicle is approaching.

Write one possible state as a mathematical tuple. Explain why
**intersection position or time alone** would not be an adequate state
description.

**(b)** Define a suitable action space (`\mathcal `{=tex}A). State
whether you are choosing a discrete or continuous action representation,
and give at least three possible actions. Make clear which actions are
available at a decision step.

**(c)** Define a reward function (R(s,a,s')). It should reflect the
city's objectives and include at least: - a cost for vehicle waiting or
queue growth; - a cost for unsafe behaviour or conflict with
pedestrians; and - a benefit for clearing an emergency vehicle.

Use symbolic weights (for example,
(`\lambda`{=tex}\_1,`\lambda`{=tex}\_2,`\lambda`{=tex}\_3)) rather than
inventing numerical values. Explain the meaning and sign of each term.
Your reward should score outcomes, not prescribe a complete sequence of
actions.

**(d)** Specify the transition model (P(s'\\mid s,a)). Explain why it
may be stochastic even if the controller's chosen action is
deterministic. Give one example of an uncertain event that can lead to
different next states after the same action.

**(e)** Write the complete MDP tuple: \[
(`\mathcal `{=tex}S,`\mathcal `{=tex}A,P,R,`\gamma`{=tex}). \] State a
reasonable interpretation for (`\gamma`{=tex}) in this application.
Explain what a very small value of (`\gamma`{=tex}) would prioritise
compared with a value closer to (1).

**(f)** Discuss the Markov property. State what it means for your
proposed state representation, and describe one piece of historical
information that could matter if it were omitted from the state. Explain
how you would augment the state to address that omission.

**(g)** Is this naturally an episodic or continuing task? Justify your
choice. Could a simulator still create episodes for training
convenience? Briefly distinguish the underlying task from the way
training runs are packaged.

------------------------------------------------------------------------

# Problem 3 --- The Explorer's Dilemma

*Return, policies, values, models, and exploration*

A research team is testing a small delivery robot inside a warehouse. At
a particular junction, the robot has learned that the left corridor is
usually safe and gives a modest reward. The right corridor is
unfamiliar: it may contain a faster route, but it may also lead to a
dead end. The robot must decide whether to rely on what it already knows
or gather more information.

For one trial, the rewards received after the current time (t) are: \[
R\_{t+1}=2,`\qquad `{=tex}R\_{t+2}=-1,`\qquad `{=tex}R\_{t+3}=4, \] and
the episode terminates immediately after the third reward.

### Questions

**(a)** For (`\gamma=0.8`{=tex}), calculate the return (G_t). Show the
discounted-return expression and every substitution. Then write the
recursive identity relating (G_t), (R\_{t+1}), and (G\_{t+1}).

**(b)** Explain the effect of choosing (`\gamma`{=tex}) close to (0)
versus close to (1). Give two reasons for discounting future rewards, as
discussed in the notes. Your explanation should distinguish the weight
assigned to a reward from the reward's actual magnitude.

**(c)** Define a deterministic policy and a stochastic policy. Write the
mathematical expression for each. In the warehouse setting, give an
example of a stochastic policy that assigns probabilities to the left
and right actions at the junction.

**(d)** Define the state-value function (v\^`\pi`{=tex}(s)) and
action-value function (q\^`\pi`{=tex}(s,a)) using expected return.
Explain, in words, the different questions each function answers. Then
derive or state the relationship: \[
v\^`\pi`{=tex}(s)=`\sum`{=tex}\_{a`\in`{=tex}`\mathcal `{=tex}A}`\pi`{=tex}(a\\mid
s)q\^`\pi`{=tex}(s,a). \] Explain why this is a weighted average.

**(e)** The robot has estimated the following action values at a
junction: \[
q^`\pi`{=tex}(s,`\text{left}`{=tex})=5,`\qquad `{=tex}q^`\pi`{=tex}(s,`\text{right}`{=tex})=9.
\] Under a policy that chooses left with probability (0.7) and right
with probability (0.3), calculate (v\^`\pi`{=tex}(s)). What would the
value be under a policy that chooses right with probability (1)?

**(f)** Define a model of the environment in terms of its transition
probabilities and reward function. Distinguish **model-based** and
**model-free** RL. Explain which description applies to a learner that
plans using an estimated transition model, and which applies to a
learner that updates its action values directly from experience without
constructing such a model.

**(g)** Explain the exploration--exploitation dilemma in the robot's
situation. Then: - describe how an (`\epsilon`{=tex})-greedy strategy
chooses an action, including the roles of (1-`\epsilon`{=tex}) and
(`\epsilon`{=tex}); - explain why (`\epsilon`{=tex}) is often decayed
over time; and - describe how the temperature (`\tau`{=tex}) affects the
Softmax (Boltzmann) action probabilities. Write the Softmax probability
formula.

------------------------------------------------------------------------

# Problem 4 --- The Mountain Rescue Dispatch

*Markov processes, reward processes, and Bellman expectation equations*

A rescue organisation operates a drone in a mountain range. For this
simplified model, the drone's navigation system has three states:

-   (B): **Base** --- the drone is at its launch base;
-   (V): **Valley** --- the drone is travelling through a valley;
-   (R): **Rescue zone** --- the drone has reached the rescue zone.

For the first part of the analysis, the drone has no control over its
route. Its movement follows the transition matrix below, with rows and
columns ordered as ((B,V,R)): \[ P=
```{=tex}
\begin{bmatrix}
0.2&0.8&0\\
0&0.5&0.5\\
0&0&1
\end{bmatrix}
```
. \] The expected immediate rewards associated with the states are: \[
`\mathbf `{=tex}R=
```{=tex}
\begin{bmatrix}
1\\2\\0
\end{bmatrix}
```
. \] Take (`\gamma=0.5`{=tex}).

### Questions

**(a)** Verify that (P) is a valid transition matrix by checking its
entries and row sums. Interpret one row of the matrix in the context of
the drone.

**(b)** Explain why the first model is a **Markov process (Markov
chain)** rather than an MRP or an MDP. Then explain what additional
ingredients turn it into an MRP, and what further ingredient turns it
into an MDP. State the standard tuple for each of these three objects,
using the notation in the notes.

**(c)** State the Markov property mathematically. Explain why the
current state must contain enough information to determine the
distribution of the next state, without requiring the full sequence of
earlier states.

**(d)** Treat the supplied system as an MRP. Write the Bellman equation
for (v(s)) in scalar form for each of (B,V,R). Solve the equations to
obtain (v(B)), (v(V)), and (v(R)). Show your algebra clearly.

**(e)** Write the same MRP Bellman relationship in matrix form: \[
`\mathbf `{=tex}v=`\mathbf `{=tex}R+`\gamma `{=tex}P`\mathbf `{=tex}v.
\] Rearrange it into a linear system and state the closed-form solution
when the inverse exists. Explain why direct matrix inversion becomes
impractical for sufficiently large state spaces.

**(f)** The rescue team now allows a controller to choose between two
actions in each non-terminal state: (a_1), "take the sheltered route",
and (a_2), "take the direct route". Explain what must now be specified
to describe an MDP. In particular, distinguish (P(s'\\mid s,a)) from the
action-independent transition matrix supplied earlier, and distinguish
(R(s,a,s')) from (R_s).

------------------------------------------------------------------------

# Problem 5 --- The Championship Strategy Room

*Policy evaluation, optimality, and the algorithmic landscape*

A racing team is preparing for a championship circuit. At one corner,
the car can choose between two actions:

-   (a_1): **smooth line** --- immediate reward (1), followed by a state
    whose optimal value is (5);
-   (a_2): **aggressive line** --- immediate reward (2), followed by a
    state whose optimal value is (3).

The discount factor is (`\gamma=0.9`{=tex}). The team wants to
understand not only which action is best, but also how different RL
algorithms approach this kind of problem.

### Questions

**(a)** Calculate (q\^*(s,a_1)) and (q\^*(s,a_2)) using a one-step
lookahead. Then calculate (v\^\*(s)) and identify an optimal action.
Explain why selecting the action with the larger immediate reward would
be misleading.

**(b)** Define (v\^*(s)) and (q\^*(s,a)) in terms of maximisation over
policies. State what it means for one policy (`\pi`{=tex}) to be at
least as good as another policy (`\pi`{=tex}'). Why is this comparison a
partial ordering rather than necessarily a total ordering?

**(c)** State the relationship between the optimal action-value function
and an optimal policy: \[
`\pi`{=tex}\^\*(s)`\in`{=tex}`\arg`{=tex}`\max`{=tex}\_{a`\in`{=tex}`\mathcal `{=tex}A}q\^\*(s,a).
\] Explain the significance of the optimal-policy theorem described in
the notes: what is shared by all optimal policies?

**(d)** Write the Bellman optimality equations for (v\^*(s)) and
(q\^*(s,a)). Then explain the key difference between the Bellman
expectation equations for a fixed policy and the Bellman optimality
equations. Why does the maximisation operation make the optimality
equation non-linear, and why does this mean the MRP-style closed-form
matrix solution is generally unavailable?

**(e)** A junior engineer claims: "If I know the Bellman equation, I
already know how to solve every RL problem." Explain why this is not
correct. Compare the following methods by stating their central idea and
whether they require a full environment model: - Dynamic Programming
(value iteration / policy iteration); - Monte Carlo evaluation; -
Temporal-Difference learning; - Q-Learning; - SARSA; - Actor--Critic /
Deep RL.

**(f)** Write the Q-Learning update from the notes and identify the
learning rate (`\alpha`{=tex}), the immediate reward (r), the discount
factor (`\gamma`{=tex}), and the TD error. Then write the SARSA update
by making the appropriate replacement in the target. Explain the
distinction between off-policy Q-Learning and on-policy SARSA in terms
of which policy's behaviour is being evaluated or learned.

**(g)** A final engineer says that "exploration is only needed before
training; once the agent has a policy, exploration and exploitation are
no longer relevant." Briefly assess this claim using the Week 1
definitions. Your answer should connect exploration, exploitation, and
the objective of learning a policy with high expected return.

------------------------------------------------------------------------

## Submission checklist

Before submitting, make sure that:

-   [ ] All five problems are attempted.
-   [ ] Every symbol is defined and notation is consistent.
-   [ ] Probability distributions and transition-matrix rows are valid.
-   [ ] All calculations show intermediate steps.
-   [ ] Explanations distinguish immediate reward from long-term return.
-   [ ] Bellman expectation and Bellman optimality equations are not
    conflated.
-   [ ] The work is handwritten and independently reasoned.

**End of Assignment 1 --- Week 1**
