from gridworld import GridWorld
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt

# instantiate the gridworld object
world = GridWorld(size=5, 
                  state_includes_location=True, 
                  state_includes_sensory=False, 
                  randomize_each_trial=False
                  )

# do Q learning here
# plot the cumulative reward vs. step #
# and after learning, visualize the agent's behavior in the world

# --- Initialization ---
Q = pd.DataFrame()
state = str(world.reset())
actions = world.get_actions(state)
gamma = 0.9
alpha = 0.1
epsilon = 0.1
steps = 5000
rewards = []

# --- Training (Q-learning) ---
for step in range(steps):

    # Optimistic initialization for unvisited states
    if state not in Q.index:
        Q.loc[state, actions] = 1

    # Epsilon-greedy action selection
    if np.random.random() < epsilon:
        action = np.random.choice(actions)
    else:
        action = Q.loc[state].idxmax()
    
    # Step environment and record reward
    new_state, reward = world.step(action)
    rewards.append(reward)
    new_state = str(new_state)
    
    if new_state not in Q.index:
        Q.loc[new_state, actions] = 1

    # Bellman update
    rpe = (reward + gamma * Q.loc[new_state].max()) - Q.loc[state, action]
    Q.loc[state, action] += alpha * rpe
    state = new_state

# --- Visualization (Greedy policy) ---
state = str(world.reset())

for _ in range(30):
    world.render()
    plt.pause(0.2)
    action = Q.loc[state].idxmax()
    new_state, _ = world.step(action)
    state = str(new_state)

# --- Plot cumulative reward ---
plt.close()
plt.figure()
plt.plot(np.cumsum(rewards))
plt.xlabel('Step')
plt.ylabel('Cumulative Reward')
plt.title('Task 1: Q-Learning Cumulative Reward')
plt.show()



# Now set the world to re-randomize after each trial. What goes wrong? Why?
"""
The agent fails most of the time to learn to navigate the world. 
e.g. if in trial 1, the agent learns that move to (1, 3) is rewarded, the next trial 
moving (1,3) might present a penalty; then in this trial it learns to stop moving to (1,3),
but maybe next time it might reward, or no penalty is present, but the agent doesn't have a way to know this,
being able to only learn from its memory. One good solution for randomization is, instead of
giving it coordinates, give it sensory data, i.e. being able to see what's around might improve the model
when being randomized.
"""