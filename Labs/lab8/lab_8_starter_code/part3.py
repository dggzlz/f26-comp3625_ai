from gridworld import GridWorld
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# instantiate the gridworld object
world = GridWorld(size=5, 
                  state_includes_location=False, 
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=True
                  )

# --- Helper functions ---
def choose_action(w, actions, feat_v):
    """Compute Q-values via dot product and break max ties randomly."""
    q_values = pd.Series({a: np.dot(w[a], feat_v) for a in actions})
    action = np.random.choice(q_values[q_values == q_values.max()].index)
    return q_values, action

def get_features(s):
    """Extract sensory features from state dict and append a constant bias term."""
    return np.array(list(s.values()) + [1.0])

# Write an agent that uses function approximation to solve this world
# --- Initialization ---
state = world.reset()
feat_vector = get_features(state)
actions = world.get_actions(state)
gamma = 0.9
alpha = 0.05
epsilon = 0.3
steps = 20000
rewards = []

# Initialize weight vector for each action (12 sensory features + 1 bias)
weights = {action: np.zeros(len(feat_vector)) for action in actions}

# --- Training (Linear function approximation) ---
for _ in range(steps):

    # Epsilon-greedy action selection
    if np.random.random() < epsilon:
        action = np.random.choice(actions)
    else:
        _, action = choose_action(weights, actions, feat_vector)
    
    # Step environment and compute next-state features/max Q
    new_state, reward = world.step(action)
    new_feat_vector = get_features(new_state)
    q_values, _ = choose_action(weights, actions, new_feat_vector)
    q_value = q_values.max()
    rewards.append(reward)

    # Bellman error and weight update
    rpe = (reward + gamma * q_value) - np.dot(weights[action], feat_vector)
    weights[action] += alpha * rpe * feat_vector
    feat_vector = new_feat_vector

# --- Visualization ---
state = world.reset()
feat_vector = get_features(state)

for _ in range(50):
    world.render()
    plt.pause(0.2)

    # to avoid getting stuck at a certain spot
    if np.random.random() < epsilon:
        action = np.random.choice(actions)
    else:
        _, action = choose_action(weights, actions, feat_vector)

    new_state, _ = world.step(action)
    feat_vector = get_features(new_state)

# --- Plot cumulative reward ---
plt.close()    
plt.figure()
plt.plot(np.cumsum(rewards))
plt.xlabel('Step')
plt.ylabel('Cumulative Reward')
plt.title('Task 3: Function Approximation Cumulative Reward')
plt.show()




# As in task 1, visualize the agent navigating the world after it has finished learning. 
# Why can this agent handle the re-randomizing world better than the Q-learning agent from task 1?
"""
This agent is better because rather than learning from where it is, it learns from what surrounds it. 
It learns general rules about what it can sense, and when the world is randomized, those rules stick with it. 
The agent has a better understading of what could mean to move from one block to the next one because of its sensory data. 

However, because the agent it's greedy, and doesn't remember where it comes from, 
it still gets stuck sometimes and never reaches the goal.
"""

# Why would a Q-learning agent take much longer to learn from these features, than from the 
# state in task 1? Why does function approximation not suffer from the same problem?
"""
For task 1, Q-learning only stores a world of 5x5 = 25 states, but for this world, its features represent 4x4x4x4 combination,
which would make the table of size 256. Because Q-learning treats each combination as a separate row, and updates one row at a time,
it takes too long to visit 256 states individually. 

On the other hand, in function approximation the agent learns some sort of generalization, by only learning a small number feature 
weights per action (13 weights). E.g. A move 'up' with hazard_up = 1 will translate to any other state where hazard_up = 1.
"""