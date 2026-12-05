import numpy as np
import matplotlib.pyplot as plt
from gridworld import GridWorld
from RLAgent import RLAgent
from GA import GA
import random

LIFESPAN = 1000
POP_SIZE = 100
GENERATIONS = 10 
SEED = 42

def fitness_function(world, genome, lifespan):
    state = world.reset()
    actions = world.get_actions(state)
    agent = RLAgent(w_size=len(state) + 1, 
                    initial_weights=genome, 
                    actions=actions)
    return sum(agent.train(world, steps=lifespan))

def fitness_function(world, genome, lifespan, seed):
    state = world.reset()
    actions = world.get_actions(state)
    agent = RLAgent(w_size=len(state) + 1,
                    initial_weights=genome,
                    actions=actions)

    random.seed(seed)
    innate = sum(agent.run(world, learn=False, steps=lifespan)) # reward before learning

    random.seed(seed)                                             
    learned = sum(agent.train(world, steps=lifespan)) # reward after learning

    return learned, {'innate': innate, 'learned_weights': agent.weights.copy()}

if __name__ == "__main__":
    np.random.seed(SEED)

    world = GridWorld(size=5, 
                      state_includes_location=False,
                      state_includes_sensory=True, 
                      randomize_each_trial=True)

    state = world.reset()
    actions = world.get_actions(state)
    w_size = len(state) + 1

    wrapper = lambda genome, generation: fitness_function(world, genome, LIFESPAN, seed=SEED + generation)
    
    ga = GA(n_dim=len(actions) * w_size, 
            fitness_function=wrapper, 
            pop_size=POP_SIZE)
    
    ga.run(generations=GENERATIONS)

    # The control, learning from all-zero weights and no GA
    zero = np.zeros(len(actions) * w_size)
    base = [fitness_function(world, zero, LIFESPAN, seed=10_000 + k)[0] for k in range(30)]
    print(f"\nlearning from zero weights and no GA: mean = {np.mean(base):.2f}")

    # converting dicts and lists to numpy arrays to help with plotting
    genomes = np.array(ga.all_genomes)                                    
    learned_w = np.array([[i['learned_weights'].ravel() for i in gen]
                          for gen in ga.all_info])                       
    learned_scores = np.array(ga.all_scores)                              
    innate_scores = np.array([[i['innate'] for i in gen] for gen in ga.all_info], dtype=float)
    change_norm = np.linalg.norm(learned_w - genomes, axis=2)             

    # plotting layout
    gens = np.arange(1, GENERATIONS + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # innate vs learning performance
    axes[0].plot(gens, learned_scores.mean(axis=1), label='with learning')
    axes[0].plot(gens, innate_scores.mean(axis=1), label='innate (before learning)')
    axes[0].axhline(np.mean(base), color='gray', linestyle='--', label='learn from zero and no GA')
    axes[0].set_xlabel('generation'); axes[0].set_ylabel('reward per lifetime')
    axes[0].set_title('Fitness'); axes[0].legend()

    # how much agents change during their lifetime 
    axes[1].plot(gens, change_norm.mean(axis=1))
    axes[1].set_xlabel('generation'); axes[1].set_ylabel('mean (learned - initial)')
    axes[1].set_title('Amount learned per lifetime')

    plt.tight_layout()
    plt.show()
