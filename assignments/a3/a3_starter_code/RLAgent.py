import numpy as np

class RLAgent:
    
    def __init__(self, alpha, gamma, epsilon, w_size, actions, initial_weights=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        if initial_weights is None:
            self.initial_weights = np.zeros((len(actions), w_size))
        else:
            self.initial_weights = initial_weights.copy()

        self.weights = self.initial_weights.copy()
        self.actions = list(actions)
        self.action_map = {actions[idx]: idx for idx in range(len(self.actions))}

    def get_features(self, s):
        return np.array(list(s.values()) + [1.0])


    def choose_action(self, feat_vec, explore=True):
        if explore and np.random.random() < self.epsilon:
            action = np.random.choice(self.actions)
        else:
            q_values = self.weights @ feat_vec
            action = np.flatnonzero(q_values == (q_values.max()))
        
        return q_values, action
    
    def update(self):
        pass

    def train(self):
        pass

    def run(self):
        pass
    