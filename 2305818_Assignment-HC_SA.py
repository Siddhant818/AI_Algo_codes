import random
import math

grid = [
    [0, 0, 0, 0],
    [1, 1, 0, 1],
    [0, 0, 0, 0],
    [0, 1, 1, 0]
]

ROWS, COLS = len(grid), len(grid[0])
start = (0, 0)
goal = (3, 3)

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def get_neighbors(r, c):
    moves = [(1,0), (-1,0), (0,1), (0,-1)]
    valid = []
    for dr, dc in moves:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
            valid.append((nr, nc))
    return valid

def steepest_hill_climbing(start):
    current = start
    path = [current]

    while True:
        current_h = manhattan(current, goal)
        neighbors = get_neighbors(*current)

        if not neighbors:
            break

        best = min(neighbors, key=lambda x: manhattan(x, goal))
        best_h = manhattan(best, goal)

        if best_h >= current_h:
            break  # local maximum / plateau

        current = best
        path.append(current)

        if current == goal:
            break

    return path

def stochastic_hill_climbing(start):
    current = start
    path = [current]

    while True:
        current_h = manhattan(current, goal)

        better_neighbors = [
            n for n in get_neighbors(*current)
            if manhattan(n, goal) < current_h
        ]

        if not better_neighbors:
            break

        current = random.choice(better_neighbors)
        path.append(current)

        if current == goal:
            break

    return path

def simulated_annealing(start, T=100, cooling_rate=0.95):
    current = start
    path = [current]

    while T > 1:
        if current == goal:
            break

        neighbors = get_neighbors(*current)
        if not neighbors:
            break

        next_state = random.choice(neighbors)
        delta = manhattan(current, goal) - manhattan(next_state, goal)

        if delta > 0:
            current = next_state
        else:
            probability = math.exp(delta / T)
            if random.random() < probability:
                current = next_state

        path.append(current)
        T *= cooling_rate

    return path

print("Steepest Hill Climbing Path:")
print(steepest_hill_climbing(start))

print("\nStochastic Hill Climbing Path:")
print(stochastic_hill_climbing(start))

print("\nSimulated Annealing Path:")
print(simulated_annealing(start))
