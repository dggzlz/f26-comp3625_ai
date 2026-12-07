import numpy as np
import matplotlib.pyplot as plt
from gridworld import GridWorld
from RLAgent import RLAgent
from GA import GA

def fitness_function(world, genome, lifespan):
    state = world.reset()
    actions = world.get_actions(state)
    agent = RLAgent(w_size=len(state) + 1, 
                    initial_weights=genome, 
                    actions=actions)
    return sum(agent.train(world, steps=lifespan))

if __name__ == "__main__":
    world = GridWorld(size=5, 
                      state_includes_location=False,
                      state_includes_sensory=True, 
                      randomize_each_trial=True)

    state = world.reset()
    actions = world.get_actions(state)
    w_size = len(state) + 1
    wrapper = lambda genome: fitness_function(world, genome, lifespan=1000)
    ga = GA(n_dim=len(actions) * w_size, 
            fitness_function=wrapper, 
            pop_size=100)
    ga.run(generations=10)
