from population import Population
from fitness import strength

def run_ga(pop_size=50, generations=100, mutation_rate=0.1):
    pop = Population(size=pop_size)

    print(f"{'Gen':>5} | {'Best Strength':>14} | Best Chromosome")
    print("-" * 75)

    for gen in range(1, generations + 1):
        pop.evolve(mutation_rate)
        best = pop.best()
        s = strength(best)
        if gen % 10 == 0 or gen == 1:
            print(f"{gen:>5} | {s:>14.4f} | {best}")

    return pop.best(), strength(pop.best())