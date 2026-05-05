import heapq
import math
from collections import deque
import matplotlib.pyplot as plt

# ---------------- GRID ----------------
grid = [
    [0, 0, 0, 0, 1],
    [1, 1, 0, 0, 1],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0]
]

ROWS, COLS = len(grid), len(grid[0])
start = (0, 0)
goal = (4, 4)

# ---------------- HELPERS ----------------

def is_valid(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS and grid[r][c] == 0

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def euclidean(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

# ---------------- BFS ----------------

def bfs():
    queue = deque([(start, [start])])
    visited = set([start])

    while queue:
        (r, c), path = queue.popleft()

        if (r, c) == goal:
            return path

        for dr, dc in [(0,1),(1,0),(0,-1),(-1,0)]:
            nr, nc = r + dr, c + dc
            if is_valid(nr, nc) and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append(((nr, nc), path + [(nr, nc)]))
    return None

# ---------------- UNIFORM COST SEARCH ----------------

def ucs():
    pq = [(0, start, [start])]
    visited = set()

    while pq:
        cost, (r, c), path = heapq.heappop(pq)

        if (r, c) == goal:
            return path

        if (r, c) in visited:
            continue
        visited.add((r, c))

        for dr, dc in [(0,1),(1,0),(0,-1),(-1,0)]:
            nr, nc = r + dr, c + dc
            if is_valid(nr, nc):
                heapq.heappush(pq, (cost + 1, (nr, nc), path + [(nr, nc)]))
    return None

# ---------------- A* SEARCH ----------------

def astar(allow_diagonal=False):
    pq = []
    heapq.heappush(pq, (0, start, [start], 0))
    visited = set()

    directions = [
        (0,1),(1,0),(0,-1),(-1,0)
    ]
    if allow_diagonal:
        directions += [(1,1),(1,-1),(-1,1),(-1,-1)]

    while pq:
        f, (r, c), path, g = heapq.heappop(pq)

        if (r, c) == goal:
            return path

        if (r, c) in visited:
            continue
        visited.add((r, c))

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if is_valid(nr, nc):
                new_g = g + 1
                h = euclidean((nr, nc), goal) if allow_diagonal else manhattan((nr, nc), goal)
                heapq.heappush(pq, (new_g + h, (nr, nc), path + [(nr, nc)], new_g))
    return None

# ---------------- VISUALIZATION ----------------

def plot_path(path, title):
    plt.figure(figsize=(5,5))
    plt.imshow(grid, cmap="gray_r")

    if path:
        x = [p[1] for p in path]
        y = [p[0] for p in path]
        plt.plot(x, y, color="red", linewidth=2)
        plt.scatter(x[0], y[0], color="green", s=100, label="Start")
        plt.scatter(x[-1], y[-1], color="blue", s=100, label="Goal")

    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

# ---------------- RUN & COMPARE ----------------

bfs_path = bfs()
ucs_path = ucs()
astar_manhattan = astar(False)
astar_euclidean = astar(True)

plot_path(bfs_path, "BFS Path")
plot_path(ucs_path, "Uniform Cost Search Path")
plot_path(astar_manhattan, "A* (Manhattan Heuristic)")
plot_path(astar_euclidean, "A* (Euclidean Heuristic)")
