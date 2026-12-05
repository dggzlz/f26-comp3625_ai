import numpy as np

class GA:
    """
    evolves a population of genomes. each genome is a 1D numpy array of numbers.
    """

    def __init__(self, n_dim, fitness_function, pop_size=50,
                 crossover_rate=0.8, mutation_rate=0.1, mutation_size=0.1,
                 tournament_size=3, elite_size=2):
        self.fitness_function = fitness_function  # genome -> score (higher is better)
        self.pop_size = pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate        # chance each gene is mutated
        self.mutation_size = mutation_size        # how big a mutation can be
        self.tournament_size = tournament_size
        self.elite_size = elite_size              # best genomes copied unchanged

        # first generation: small random values
        self.population = np.random.uniform(-0.1, 0.1, size=(pop_size, n_dim))

        # results saved after each generation, for plotting later
        self.best_scores = []
        self.mean_scores = []
        self.mean_genomes = []

        # per-generation logs to compare innate genome vs learned weights
        self.all_genomes = []
        self.all_scores = []
        self.all_info = []

    def select_parent(self, scores):
        """tournament: pick a few random genomes, return the one with the best score."""
        contenders = np.random.choice(self.pop_size, self.tournament_size, replace=False)
        winner = contenders[np.argmax(scores[contenders])]
        return self.population[winner]

    def crossover(self, parent1, parent2):
        """child is a random mix (weighted average) of both parents."""
        if np.random.random() > self.crossover_rate:
            return parent1.copy()  # no crossover this time
        alpha = np.random.random()
        return alpha * parent1 + (1 - alpha) * parent2

    def mutate(self, genome):
        """each gene has a small chance of being nudged up or down."""
        child = genome.copy()
        for i in range(len(child)):
            if np.random.random() < self.mutation_rate:
                child[i] += np.random.uniform(-self.mutation_size, self.mutation_size)
        return child

    def step(self):
        """run one generation: score everyone, then breed the next population."""
        # 1. score every genome
        generation = len(self.best_scores)
        results = [self.fitness_function(genome, generation) for genome in self.population]
        scores = np.array([r[0] for r in results], dtype=float)
        info = [r[1] for r in results]

        # 2. save results for this generation
        self.best_scores.append(scores.max())
        self.mean_scores.append(scores.mean())
        self.mean_genomes.append(self.population.mean(axis=0))

        self.all_genomes.append(self.population.copy())
        self.all_scores.append(scores.copy())
        self.all_info.append(info)

        print(f'Generation {len(self.best_scores)}: best = {scores.max():.2f}, mean = {scores.mean():.2f}')

        # 3. elitism: the best genomes go straight into the next generation
        best_first = np.argsort(scores)[::-1]
        new_population = [self.population[i].copy() for i in best_first[:self.elite_size]]

        # 4. fill the rest with children of good parents
        while len(new_population) < self.pop_size:
            parent1 = self.select_parent(scores)
            parent2 = self.select_parent(scores)
            child = self.crossover(parent1, parent2)
            child = self.mutate(child)
            new_population.append(child)

        self.population = np.array(new_population)

    def run(self, generations):
        """run the GA for a number of generations."""
        for _ in range(generations):
            self.step()


if __name__ == '__main__':
    # test: evolve 10 numbers towards 0.5
    def fitness(genome, generation):
        return -np.sum((genome - 0.5) ** 2), {}

    ga = GA(n_dim=10, fitness_function=fitness, pop_size=100)
    ga.run(generations=30)

