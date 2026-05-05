from collections import deque

def bfs(maze, start, goal):
    rows, cols = len(maze), len(maze[0])
    queue = deque([(start, [start])])
    visited = set([start])
    nodes_explored = 0

    while queue:
        (x, y), path = queue.popleft()
        nodes_explored += 1

        if (x, y) == goal:
            return path, nodes_explored

        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            nx, ny = x + dx, y + dy

            if 0 <= nx < rows and 0 <= ny < cols:
                if maze[nx][ny] == 1 and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append(((nx, ny), path + [(nx, ny)]))

    return None, nodes_explored


def dfs(maze, start, goal):
    rows, cols = len(maze), len(maze[0])
    stack = [(start, [start])]
    visited = set([start])
    nodes_explored = 0

    while stack:
        (x, y), path = stack.pop()
        nodes_explored += 1

        if (x, y) == goal:
            return path, nodes_explored

        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            nx, ny = x + dx, y + dy

            if 0 <= nx < rows and 0 <= ny < cols:
                if maze[nx][ny] == 1 and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    stack.append(((nx, ny), path + [(nx, ny)]))

    return None, nodes_explored


maze = [
    [1, 0, 1, 1],
    [1, 1, 1, 0],
    [0, 0, 1, 1],
    [1, 1, 1, 1]
]

start = (0, 0)
goal = (3, 3)

bfs_path, bfs_nodes = bfs(maze, start, goal)
dfs_path, dfs_nodes = dfs(maze, start, goal)

print("BFS Shortest Path:", bfs_path)
print("BFS Nodes Explored:", bfs_nodes)
print("DFS Path:", dfs_path)
print("DFS Nodes Explored:", dfs_nodes)
