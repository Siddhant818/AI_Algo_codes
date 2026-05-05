import random
from chromosome import Chromosome
from fitness import strength

class Population:
    def __init__(self, size=50):
        self.size = size
        self.individuals = []
        self._initialize()

    def _initialize(self):
        """Create initial population, repair infeasible chromosomes."""
        while len(self.individuals) < self.size:
            c = Chromosome()
            c.repair()   # ensure constraints are met from start
            self.individuals.append(c)

    def select(self):
        """Tournament selection — pick best of 3 random candidates."""
        candidates = random.sample(self.individuals, 3)
        return max(candidates, key=strength)

    def crossover(self, parent1, parent2):
        """Single-point crossover on the 4 genes."""
        genes_p1 = [parent1.M, parent1.T, parent1.L, parent1.F]
        genes_p2 = [parent2.M, parent2.T, parent2.L, parent2.F]
        point = random.randint(1, 3)
        child_genes = genes_p1[:point] + genes_p2[point:]
        child = Chromosome(*child_genes)
        child.repair()
        return child

    def mutate(self, chromosome, mutation_rate=0.1):
        """Randomly perturb each gene with given probability."""
        if random.random() < mutation_rate:
            chromosome.M += random.uniform(-5, 5)
        if random.random() < mutation_rate:
            chromosome.T += random.uniform(-3, 3)
        if random.random() < mutation_rate:
            chromosome.L += random.uniform(-5, 5)
        if random.random() < mutation_rate:
            chromosome.F += random.uniform(-2, 2)
        chromosome.repair()
        return chromosome

    def evolve(self, mutation_rate=0.1):
        """Create the next generation."""
        new_gen = []
        # Elitism — keep the best individual
        best = max(self.individuals, key=strength)
        new_gen.append(best)

        while len(new_gen) < self.size:
            p1 = self.select()
            p2 = self.select()
            child = self.crossover(p1, p2)
            child = self.mutate(child, mutation_rate)
            new_gen.append(child)

        self.individuals = new_gen

    def best(self):
        return max(self.individuals, key=strength)