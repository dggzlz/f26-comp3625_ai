import numpy as np
from gridworld import GridWorld

class RLAgent:
    
    def __init__(self, alpha, gamma, epsilon, w_size, actions, initial_weights=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        if initial_weights is None:
            self.initial_weights = np.zeros((len(actions), w_size))
        else:
            self.initial_weights = initial_weights.copy().reshape((len(actions), w_size))

        self.weights = self.initial_weights.copy()
        self.actions = list(actions)
        self.action_map = {self.actions[idx]: idx for idx in range(len(self.actions))}

    def get_features(self, state):
        return np.array(list(state.values()) + [1.0])


    def choose_action(self, feat_vec, explore=True):
        if explore and np.random.random() < self.epsilon:
            action = np.random.choice(self.actions)
        else:
            q_values = self.weights @ feat_vec
            idx = np.random.choice(np.flatnonzero(q_values == (q_values.max())))
            action = self.actions[idx]
        
        return action
    
    def update(self, feat_vec, a, r, new_feat_vec):
        action_idx = self.action_map[a]
        q_value = (self.weights @ new_feat_vec).max()
        rpe = (r + self.gamma * q_value) - np.dot(self.weights[action_idx], feat_vec)
        self.weights[action_idx] += self.alpha * rpe * feat_vec


    def train(self, world, steps=20000):
        return self.run(world, learn=True, steps=steps)

    def run(self, world, learn=False, explore=True, steps=20000):
        rewards_list = []
        state = world.reset()
        feat_vec = self.get_features(state)

        for _ in range(steps):
            action = self.choose_action(feat_vec, explore=explore)
            new_state, reward = world.step(action)
            rewards_list.append(reward)
            new_feat_vec = self.get_features(new_state)
            
            if learn:
                self.update(feat_vec, action, reward, new_feat_vec)
            
            feat_vec = new_feat_vec

        return rewards_list


if __name__ == '__main__':
    world = GridWorld(size=5, 
                  state_includes_location=False, 
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=True
                  )
    state = world.reset()
    actions = world.get_actions(state)
    w_size = len(np.array(list(state.values()) + [1.0]))
    agent = RLAgent(alpha=0.05, gamma=0.9, epsilon=0.3, w_size=w_size, actions=actions)
    rewards = agent.train(world, steps=20000)
    print(f"first half = {sum(rewards[:5000]):.2f}\n")
    print(f"second half = {sum(rewards[5000:]):.2f}\n")
    print(f"weights = {np.round(agent.weights, 2)}\n")
    print(f"initial weights = {np.round(agent.initial_weights, 2)}\n")

    rewards = agent.run(world, learn=False, explore=True, steps=10000)
    print(f"weights = {np.round(agent.weights, 2)}\n")
    print(f"initial weights = {np.round(agent.initial_weights, 2)}\n")