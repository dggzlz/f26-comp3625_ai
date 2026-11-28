import numpy as np
from gridworld import GridWorld


class RLAgent:
    """
    Reinforcement learning agent using linear function approximation Q-learning.

    Maintains a 2D weight matrix of shape (num_actions, w_size), where each row
    stores the feature weights for one action. Keeps both `initial_weights`
    (the starting policy / genome) and `weights` (the policy updated during
    learning) so before-and-after behavior can be compared.
    """

    def __init__(self, alpha, gamma, epsilon, w_size, actions, initial_weights=None):
        """
        Initialize the RL agent's hyperparameters and policy weights.

        :param alpha: learning rate for weight updates
        :param gamma: discount factor for future rewards
        :param epsilon: probability of choosing a random exploratory action
        :param w_size: length of the feature vector (including the bias term)
        :param actions: iterable of available action names (e.g. ['up', 'right', ...])
        :param initial_weights: optional starting weights (1D genome or 2D matrix);
                                defaults to all zeros if None
        """
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        if initial_weights is None:
            self.initial_weights = np.zeros((len(actions), w_size))
        else:
            # Copy and reshape so both 1D GA genomes and 2D weight matrices work safely
            self.initial_weights = initial_weights.copy().reshape((len(actions), w_size))

        # Separate copy modified during learning, leaving initial_weights intact
        self.weights = self.initial_weights.copy()
        self.actions = list(actions)
        # Map action names (e.g. 'up') to their corresponding row index in self.weights
        self.action_map = {self.actions[idx]: idx for idx in range(len(self.actions))}

    def get_features(self, state):
        """
        Convert a GridWorld state dictionary into a 1D feature vector with a bias term.

        :param state: state dictionary returned by GridWorld
        :return: 1D NumPy array of state features followed by a constant 1.0 bias
        """
        # Append 1.0 as a constant bias feature so each action can learn a baseline preference
        return np.array(list(state.values()) + [1.0])


    def choose_action(self, feat_vec, explore=True):
        """
        Select an action using an epsilon-greedy policy over linear Q-values.

        :param feat_vec: 1D feature vector for the current state
        :param explore: if True, take a random action with probability self.epsilon
        :return: chosen action name (str)
        """
        if explore and np.random.random() < self.epsilon:
            action = np.random.choice(self.actions)
        else:
            # Compute Q-values for all actions at once via matrix-vector multiplication
            q_values = self.weights @ feat_vec
            # Break ties among actions sharing the maximum Q-value randomly
            idx = np.random.choice(np.flatnonzero(q_values == (q_values.max())))
            action = self.actions[idx]
        
        return action
    
    def update(self, feat_vec, a, r, new_feat_vec):
        """
        Perform one Q-learning weight update from a single (s, a, r, s') transition.

        :param feat_vec: feature vector of the state before the action
        :param a: action taken
        :param r: reward received from the environment
        :param new_feat_vec: feature vector of the resulting next state
        """
        action_idx = self.action_map[a]
        # Off-policy target uses the maximum Q-value available in the next state
        q_value = (self.weights @ new_feat_vec).max()
        # Temporal-difference (Bellman) error: target - current prediction
        rpe = (r + self.gamma * q_value) - np.dot(self.weights[action_idx], feat_vec)
        # Linear semi-gradient Q-learning update on the taken action's weight row
        self.weights[action_idx] += self.alpha * rpe * feat_vec


    def train(self, world, steps=20000):
        """
        Run the agent in `world` with learning enabled for `steps` steps.

        :param world: GridWorld environment instance
        :param steps: number of steps in the agent's lifetime
        :return: list of rewards received at each step
        """
        return self.run(world, learn=True, steps=steps)

    def run(self, world, learn=False, explore=True, steps=20000):
        """
        Run the agent in `world` for a fixed number of steps.

        :param world: GridWorld environment instance
        :param learn: if True, update weights after each step
        :param explore: if True, use epsilon-greedy exploration; if False, act greedily
        :param steps: number of environment steps to execute
        :return: list of rewards received at each step
        """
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