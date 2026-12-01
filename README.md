# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium



Name: Pugazh sozhan.A

R.no:212224240121




## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement



## Software Requirements



## Environment Description



## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---

## Algorithm



## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

env = gym.make("Taxi-v4")

n_states = env.observation_space.n
n_actions = env.action_space.n

action_names = {
…print("Number of actions:", n_actions)
print("Actions:", action_names)

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 20000
max_steps_per_episode = 200

alpha = 0.1          # Learning rate
gamma = 0.99         # Discount factor

epsilon = 1.0        # Initial exploration probability
epsilon_min = 0.05   # Minimum exploration probability
epsilon_decay = 0.9995

episode_rewards = []

Q = np.zeros((n_states, n_actions))


# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(state, epsilon):
    # Explore: select a random action.
    if np.random.random() < epsilon:
        return env.action_space.sample()

    # Exploit: select an action with the highest Q-value.
    # Random tie-breaking is useful when Q-values are equal.
    best_actions = np.flatnonzero(Q[state] == np.max(Q[state]))
    return int(np.random.choice(best_actions))

for episode_num in range(num_episodes):
    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps_per_episode):
        # Choose an action using the epsilon-greedy policy.
…            f"Average reward (last 500): {recent_average:.2f}"
        )

print("Q-Learning training completed.")

# Extract the state-value function and greedy policy from the Q-table.
state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)

# -------------------------------------------------
# Display Functions for Taxi-v3
# -------------------------------------------------

def print_value_function(values, number_to_show=20):
    print("\\nEstimated State-Value Function:")
    print("Showing the first", number_to_show, "states:")
    for state in range(min(number_to_show, len(values))):
        print(f"State {state:3d}: {values[state]:8.3f}")


def print_policy(policy, number_to_show=20):
    print("\\nLearned Policy:")
    print("Showing the greedy action for the first", number_to_show, "states:")
    for state in range(min(number_to_show, len(policy))):
        action = int(policy[state])
        print(f"State {state:3d}: {action_names[action]}")

print("\\nFinal Q-table shape:", Q.shape)
print("Q-table (first 10 states):")
print(np.round(Q[:10], 2))

print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-500:])
print("\\nAverage reward over last 500 episodes:", round(average_reward, 2))
window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
…env.close()


```
---

## Output






Final Q-table:

<img width="403" height="830" alt="Screenshot 2026-12-01 110159" src="https://github.com/user-attachments/assets/a5bb5b75-1a92-4a3b-a97d-ad2656caa0db" />







Estimated State-Value Function:
<img width="698" height="222" alt="Screenshot 2026-12-01 105855" src="https://github.com/user-attachments/assets/fd90ade6-c385-4102-89f3-2ac440cadbfe" />








Learned Policy:
<img width="772" height="86" alt="Screenshot 2026-12-01 105703" src="https://github.com/user-attachments/assets/088dee3b-43ca-4b7f-b86f-cc11f125be97" />






Average reward over last 1000 episodes: 

<img width="592" height="388" alt="Screenshot 2026-12-01 110029" src="https://github.com/user-attachments/assets/390aa379-2c3f-4507-963a-42a4799ce5de" />




---

## Result

```text
The Q-Learning control algorithm was successfully implemented using the Gymnasium CliffWalking-v1 environment. The agent learned action values through repeated interactions and developed a policy to reach the goal while avoiding the cliff.




```

---

## Inference

```text
Q-Learning learns the action-value function through repeated interaction with the environment.
The epsilon-greedy strategy balances exploration and exploitation.
The agent learns to avoid the cliff due to the large negative reward.
The learned policy helps the agent identify a safe path to reach the goal.
Epsilon decay gradually reduces random actions and encourages exploitation.
Repeated training improves the agent's ability to select suitable actions.
The final Q-table represents the learned action values for all states and actions.t




```

---

