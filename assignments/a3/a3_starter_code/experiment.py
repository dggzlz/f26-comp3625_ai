"""
Baldwin Effect Experiment: Tests whether behaviors learned during an agent's lifetime
in early generations are gradually absorbed into the inherited genome of later generations.
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from gridworld import GridWorld
from RLAgent import RLAgent
from GA import GA

GRID_SIZE = 6
GENERATIONS = 100
LIFESPAN = 300
POP_SIZE = 75
ALPHA = 0.05
MUTATION_SIZE = 0.15
RUNS = 30

# (action, feature) pairs tracked for genetic assimilation
TRACKED = [('right', 'hazard_right'),
           ('down', 'hazard_down'),
           ('right', 'goal_right'),
           ('down', 'goal_down')]

# Temporary buffer storing each agent's end-of-life weights within a single generation
learned_weights = []


def fitness_function(world, genome, lifespan, alpha):
    """
    Evaluates one genome over a full lifetime and records its post-learning weights.
    Returns total lifetime reward.
    """
    state = world.reset()
    actions = world.get_actions(state)
    agent = RLAgent(w_size=len(state) + 1,
                    initial_weights=genome,
                    actions=actions,
                    alpha=alpha)

    reward = sum(agent.train(world, steps=lifespan))
    learned_weights.append(agent.weights.flatten())  # Save end-of-life weights (52 genes)
    return reward


def run_ga(alpha, seed):
    """
    Runs one complete evolutionary trial for a given learning rate.
    When alpha = 0, GA is alone.
    Returns (ga, mean_learned) where mean_learned has shape (GENERATIONS, 52).
    """

    # Resetting both rngs ensures matched runs start with identical populations and grids.
    random.seed(seed)      # Controls GridWorld map generation
    np.random.seed(seed)   # Controls GA breeding and agent exploration

    world = GridWorld(size=GRID_SIZE,
                      state_includes_location=False,   # Agents only observe adjacent tiles
                      state_includes_sensory=True,
                      randomize_each_trial=True)       # Re-randomize map after each goal
    state = world.reset()
    actions = world.get_actions(state)
    w_size = len(state) + 1

    wrapper = lambda genome: fitness_function(world, genome, LIFESPAN, alpha)
    ga = GA(n_dim=len(actions) * w_size,
            fitness_function=wrapper,
            pop_size=POP_SIZE,
            mutation_size=MUTATION_SIZE)

    mean_learned = []
    for _ in range(GENERATIONS):
        learned_weights.clear()
        ga.step()  # Evaluates population, then breeds next gen
        mean_learned.append(np.mean(learned_weights, axis=0))

    return ga, np.array(mean_learned)


def plot_runs(axis, generations, values, label):
    """
    Draws the average line across runs and shades one standard error above and below it.
    """
    values = np.array(values)
    mean = values.mean(axis=0)
    if len(values) > 1:
        error = values.std(axis=0, ddof=1) / np.sqrt(len(values))
    else:
        error = np.zeros_like(mean)
    axis.plot(generations, mean, label=label)
    axis.fill_between(generations, mean - error, mean + error, alpha=0.12)


if __name__ == "__main__":
    GA_learning_runs = []
    GA_alone_runs = []

    for seed in range(RUNS):
        # Reusing each seed gives both conditions the same starting population.
        print(f"\nGA + Learning {seed + 1}/{RUNS}:")
        ga, mean_learned = run_ga(alpha=ALPHA, seed=seed)
        print(f"\nGA alone {seed + 1}/{RUNS}:")
        ga_alone, _ = run_ga(alpha=0, seed=seed)

        # Arrange weights by generation, action, and feature to select specific weight
        GA_learning_runs.append({
            "fitness": np.array(ga.mean_scores),
            "genomes": np.array(ga.mean_genomes).reshape(GENERATIONS, 4, -1),
            "learned": mean_learned.reshape(GENERATIONS, 4, -1),
        })
        GA_alone_runs.append({
            "fitness": np.array(ga_alone.mean_scores),
            "genomes": np.array(ga_alone.mean_genomes).reshape(GENERATIONS, 4, -1),
        })

    world = GridWorld(size=GRID_SIZE, state_includes_location=False, state_includes_sensory=True)
    action_names = world.get_actions()
    feature_names = list(world.reset().keys()) + ['bias']
    generations = np.arange(1, GENERATIONS + 1)

    # Figure 1:
    # First average the agents' total rewards within each generation.
    # Then average those generation scores across runs and compare the two conditions.
    fig, axis = plt.subplots()
    plot_runs(
        axis,
        generations,
        [run["fitness"] for run in GA_learning_runs],
        "GA + learning",
    )
    plot_runs(
        axis,
        generations,
        [run["fitness"] for run in GA_alone_runs],
        "GA alone",
    )
    axis.set_xlabel('generation')
    axis.set_ylabel('mean fitness (total reward)')
    axis.set_title('GA with learning vs GA alone')
    axis.legend()
    fig.tight_layout()
    fig.savefig('img/fig1_fitness.png', dpi=150)

    # Figure 2:
    # Blue and orange track average inherited weights over generations.
    # The grey line shows the average end-of-life weight learned in generation 1.
    # If blue moves toward gray more than orange does, learning may have influenced inheritance.
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for axis, (action, feature) in zip(axes.flat, TRACKED):
        a = action_names.index(action)
        f = feature_names.index(feature)
        plot_runs(
            axis,
            generations,
            [run["genomes"][:, a, f] for run in GA_learning_runs],
            'GA + learning genome',
        )
        plot_runs(
            axis,
            generations,
            [run["genomes"][:, a, f] for run in GA_alone_runs],
            'GA alone genome',
        )
        early_learned = np.mean([
            run["learned"][0, a, f] for run in GA_learning_runs
        ])
        axis.axhline(
            early_learned,
            color='gray',
            linestyle='--',
            label='generation 1 learned',
        )
        axis.set_title(f'{action} | {feature}')
        axis.set_xlabel('generation')
        axis.set_ylabel('weight')
    axes[0, 0].legend(fontsize='small')
    fig.tight_layout()
    fig.savefig('img/fig2_tracked_weights.png', dpi=150)

    # Figure 3: 
    # Compare the average inherited weight with the average end-of-life learned weight.
    # If the two lines get closer, the population's average learned and inherited weights are converging.
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for axis, (action, feature) in zip(axes.flat, TRACKED):
        a = action_names.index(action)
        f = feature_names.index(feature)
        plot_runs(
            axis,
            generations,
            [run["genomes"][:, a, f] for run in GA_learning_runs],
            'inherited starting weight',
        )
        plot_runs(
            axis,
            generations,
            [run["learned"][:, a, f] for run in GA_learning_runs],
            'learned end-of-life weight',
        )
        axis.set_title(f'{action} | {feature}')
        axis.set_xlabel('generation')
        axis.set_ylabel('average weight')
    axes[0, 0].legend(fontsize='small')
    fig.tight_layout()
    fig.savefig('img/fig3_learned_vs_inherited.png', dpi=150)

    plt.show()