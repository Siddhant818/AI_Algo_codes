# Assignment 8: Multi-Goal Navigation
# BFS (Unweighted) + A* (Weighted)
# Diagrams display automatically (no saving)

import heapq
from collections import deque
import matplotlib.pyplot as plt

# -----------------------------
# GRID DEFINITION
# -----------------------------

grid = [
    ['S', '.', '.', '#', 'G'],
    ['.', '#', '.', '.', '.'],
    ['.', '.', 'G', '#', '.'],
    ['#', '.', '.', '.', '.'],
    ['.', '.', '#', '.', 'E']
]

rows = len(grid)
cols = len(grid[0])
directions = [(-1,0), (1,0), (0,-1), (0,1)]

# -----------------------------
# FIND START, GOALS, EXIT
# -----------------------------

goals = set()
start = None
exit_pos = None

for r in range(rows):
    for c in range(cols):
        if grid[r][c] == 'S':
            start = (r, c)
        elif grid[r][c] == 'G':
            goals.add((r, c))
        elif grid[r][c] == 'E':
            exit_pos = (r, c)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def valid(r, c):
    return 0 <= r < rows and 0 <= c < cols and grid[r][c] != '#'

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# -----------------------------
# BFS (Unweighted)
# -----------------------------

def bfs():
    queue = deque()
    visited = set()

    queue.append((start, frozenset(), []))
    visited.add((start, frozenset()))

    while queue:
        position, collected, path = queue.popleft()

        if position in goals:
            collected = collected.union({position})

        if collected == goals and position == exit_pos:
            return path + [position]

        for dr, dc in directions:
            nr, nc = position[0] + dr, position[1] + dc
            if valid(nr, nc):
                state = ((nr, nc), collected)
                if state not in visited:
                    visited.add(state)
                    queue.append(((nr, nc), collected, path + [position]))

    return None

# -----------------------------
# A* (Weighted with Heuristic)
# -----------------------------

def astar():
    pq = []
    visited = set()

    heapq.heappush(pq, (0, 0, start, frozenset(), []))

    while pq:
        f, g, position, collected, path = heapq.heappop(pq)

        if (position, collected) in visited:
            continue
        visited.add((position, collected))

        if position in goals:
            collected = collected.union({position})

        if collected == goals and position == exit_pos:
            return path + [position]

        for dr, dc in directions:
            nr, nc = position[0] + dr, position[1] + dc
            if valid(nr, nc):
                new_g = g + 1

                remaining = goals - collected
                if remaining:
                    h = min(manhattan((nr, nc), goal) for goal in remaining)
                else:
                    h = manhattan((nr, nc), exit_pos)

                f = new_g + h

                heapq.heappush(pq, (
                    f,
                    new_g,
                    (nr, nc),
                    collected,
                    path + [position]
                ))

    return None

# -----------------------------
# DRAW FUNCTION (DISPLAY ONLY)
# -----------------------------

def draw_grid_with_path(path, title):
    fig, ax = plt.subplots()

    for r in range(rows):
        for c in range(cols):
            ax.text(c, rows - r - 1, grid[r][c],
                    ha='center', va='center')

    if path:
        x_vals = [pos[1] for pos in path]
        y_vals = [rows - pos[0] - 1 for pos in path]
        ax.plot(x_vals, y_vals)

    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.grid(True)
    ax.set_title(title)

    plt.show()

# -----------------------------
# RUN EVERYTHING
# -----------------------------

bfs_path = bfs()
astar_path = astar()

print("BFS Path:", bfs_path)
print("A* Path:", astar_path)

draw_grid_with_path(bfs_path, "BFS Multi-Goal Path")
draw_grid_with_path(astar_path, "A* Multi-Goal Path")
