import time
import heapq
import matplotlib.pyplot as plt
from collections import deque, defaultdict

# -----------------------------
# Graph Definition (Weighted)
# -----------------------------
graph = {
    'A': {'B': 1, 'C': 4},
    'B': {'D': 2, 'E': 5},
    'C': {'F': 3},
    'D': {'G': 1},
    'E': {'G': 2},
    'F': {'G': 2},
    'G': {}
}

# Heuristic for A* and Best First
heuristic = {
    'A': 7,
    'B': 6,
    'C': 2,
    'D': 1,
    'E': 2,
    'F': 1,
    'G': 0
}

start = 'A'
goal = 'G'


# -----------------------------
# BFS
# -----------------------------
def bfs():
    start_time = time.time()
    queue = deque([(start, [start], 0)])
    visited = set()
    nodes = 0

    while queue:
        node, path, cost = queue.popleft()
        nodes += 1

        if node == goal:
            return path, cost, nodes, time.time() - start_time

        if node not in visited:
            visited.add(node)
            for nbr, w in graph[node].items():
                queue.append((nbr, path + [nbr], cost + w))

    return None, None, nodes, time.time() - start_time


# -----------------------------
# DFS
# -----------------------------
def dfs():
    start_time = time.time()
    stack = [(start, [start], 0)]
    visited = set()
    nodes = 0

    while stack:
        node, path, cost = stack.pop()
        nodes += 1

        if node == goal:
            return path, cost, nodes, time.time() - start_time

        if node not in visited:
            visited.add(node)
            for nbr, w in graph[node].items():
                stack.append((nbr, path + [nbr], cost + w))

    return None, None, nodes, time.time() - start_time


# -----------------------------
# Uniform Cost Search
# -----------------------------
def ucs():
    start_time = time.time()
    pq = [(0, start, [start])]
    visited = set()
    nodes = 0

    while pq:
        cost, node, path = heapq.heappop(pq)
        nodes += 1

        if node == goal:
            return path, cost, nodes, time.time() - start_time

        if node not in visited:
            visited.add(node)
            for nbr, w in graph[node].items():
                heapq.heappush(pq, (cost + w, nbr, path + [nbr]))

    return None, None, nodes, time.time() - start_time


# -----------------------------
# Best First Search
# -----------------------------
def best_first():
    start_time = time.time()
    pq = [(heuristic[start], start, [start], 0)]
    visited = set()
    nodes = 0

    while pq:
        h, node, path, cost = heapq.heappop(pq)
        nodes += 1

        if node == goal:
            return path, cost, nodes, time.time() - start_time

        if node not in visited:
            visited.add(node)
            for nbr, w in graph[node].items():
                heapq.heappush(
                    pq,
                    (heuristic[nbr], nbr, path + [nbr], cost + w)
                )

    return None, None, nodes, time.time() - start_time


# -----------------------------
# A* Search
# -----------------------------
def astar():
    start_time = time.time()
    pq = [(heuristic[start], 0, start, [start])]
    visited = set()
    nodes = 0

    while pq:
        f, g, node, path = heapq.heappop(pq)
        nodes += 1

        if node == goal:
            return path, g, nodes, time.time() - start_time

        if node not in visited:
            visited.add(node)
            for nbr, w in graph[node].items():
                new_g = g + w
                new_f = new_g + heuristic[nbr]
                heapq.heappush(pq, (new_f, new_g, nbr, path + [nbr]))

    return None, None, nodes, time.time() - start_time


# -----------------------------
# Bidirectional BFS
# -----------------------------
def bidirectional_bfs():
    start_time = time.time()

    q_start = deque([(start, [start])])
    q_goal = deque([(goal, [goal])])

    visited_start = {start: [start]}
    visited_goal = {goal: [goal]}

    nodes = 0

    while q_start and q_goal:
        # expand start side
        node, path = q_start.popleft()
        nodes += 1
        for nbr in graph[node]:
            if nbr not in visited_start:
                visited_start[nbr] = path + [nbr]
                q_start.append((nbr, path + [nbr]))

                if nbr in visited_goal:
                    full_path = visited_start[nbr] + visited_goal[nbr][::-1][1:]
                    cost = path_cost(full_path)
                    return full_path, cost, nodes, time.time() - start_time

        # expand goal side
        node, path = q_goal.popleft()
        nodes += 1
        for nbr in graph:
            if node in graph[nbr]:
                if nbr not in visited_goal:
                    visited_goal[nbr] = path + [nbr]
                    q_goal.append((nbr, path + [nbr]))

                    if nbr in visited_start:
                        full_path = visited_start[nbr] + visited_goal[nbr][::-1][1:]
                        cost = path_cost(full_path)
                        return full_path, cost, nodes, time.time() - start_time

    return None, None, nodes, time.time() - start_time


def path_cost(path):
    cost = 0
    for i in range(len(path) - 1):
        cost += graph[path[i]][path[i + 1]]
    return cost


# -----------------------------
# Run All Algorithms
# -----------------------------
results = {}

algorithms = {
    "BFS": bfs,
    "DFS": dfs,
    "UCS": ucs,
    "BestFS": best_first,
    "A*": astar,
    "BiBFS": bidirectional_bfs
}

for name, func in algorithms.items():
    path, cost, nodes, t = func()
    results[name] = {
        "cost": cost,
        "nodes": nodes,
        "time": t
    }
    print(f"{name}: Path={path}, Cost={cost}, Nodes={nodes}, Time={t:.6f}s")


# -----------------------------
# Visualization
# -----------------------------
names = list(results.keys())
nodes_vals = [results[n]["nodes"] for n in names]
time_vals = [results[n]["time"] for n in names]
cost_vals = [results[n]["cost"] for n in names]

plt.figure()
plt.bar(names, nodes_vals)
plt.title("Nodes Explored Comparison")
plt.show()

plt.figure()
plt.bar(names, time_vals)
plt.title("Time Taken Comparison")
plt.show()

plt.figure()
plt.bar(names, cost_vals)
plt.title("Path Cost (Optimality)")
plt.show()
