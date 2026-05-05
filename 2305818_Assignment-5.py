import heapq

# Print puzzle in 3x3 format
def print_state(state):
    for i in range(0, 9, 3):
        print(state[i:i+3])
    print()

# Generate neighbors
def get_neighbors(state):
    neighbors = []
    zero_index = state.index(0)
    row, col = zero_index // 3, zero_index % 3

    moves = [(-1,0),(1,0),(0,-1),(0,1)]  # up, down, left, right

    for dr, dc in moves:
        new_row, new_col = row + dr, col + dc
        if 0 <= new_row < 3 and 0 <= new_col < 3:
            new_index = new_row * 3 + new_col
            new_state = list(state)
            new_state[zero_index], new_state[new_index] = new_state[new_index], new_state[zero_index]
            neighbors.append(tuple(new_state))

    return neighbors

# Uniform Cost Search
def uniform_cost_search(start, goal):
    pq = []
    heapq.heappush(pq, (0, start, []))
    visited = set()
    nodes_explored = 0

    while pq:
        cost, current, path = heapq.heappop(pq)

        if current in visited:
            continue

        visited.add(current)
        nodes_explored += 1
        new_path = path + [current]

        if current == goal:
            return new_path, cost, nodes_explored

        for neighbor in get_neighbors(current):
            if neighbor not in visited:
                heapq.heappush(pq, (cost + 1, neighbor, new_path))

    return None, None, nodes_explored

# ----------- USER INPUT -----------
print("Enter Initial State (use 0 for blank):")
start = tuple(map(int, input().split()))

print("Enter Goal State (use 0 for blank):")
goal = tuple(map(int, input().split()))

# ----------- RUN UCS -----------
path, cost, nodes = uniform_cost_search(start, goal)

# ----------- OUTPUT -----------
if path:
    print("\n✅ Solution Found!\n")
    for step, state in enumerate(path):
        print(f"Step {step}:")
        print_state(state)

    print("Solution Depth:", len(path) - 1)
    print("Total Cost:", cost)
    print("Nodes Explored:", nodes)
else:
    print("❌ No solution found.")