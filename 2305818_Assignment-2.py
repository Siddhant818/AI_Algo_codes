from collections import deque

def bidirectional_bfs(graph, start, goal):
    if start == goal:
        return [start]

    q_start = deque([start])
    q_goal = deque([goal])

    visited_start = {start: None}
    visited_goal = {goal: None}

    while q_start and q_goal:

        if q_start:
            current = q_start.popleft()

            for neighbor in graph[current]:
                if neighbor not in visited_start:
                    visited_start[neighbor] = current
                    q_start.append(neighbor)

                    if neighbor in visited_goal:
                        return build_path(visited_start, visited_goal, neighbor)


        if q_goal:
            current = q_goal.popleft()

            for neighbor in graph[current]:
                if neighbor not in visited_goal:
                    visited_goal[neighbor] = current
                    q_goal.append(neighbor)

                    if neighbor in visited_start:
                        return build_path(visited_start, visited_goal, neighbor)

    return None  


def build_path(visited_start, visited_goal, meet_point):
    path_start = []
    node = meet_point
    while node is not None:
        path_start.append(node)
        node = visited_start[node]
    path_start.reverse()

    path_goal = []
    node = visited_goal[meet_point]
    while node is not None:
        path_goal.append(node)
        node = visited_goal[node]

    return path_start + path_goal


graph = {
    'A': ['B', 'C'],
    'B': ['A', 'D', 'E'],
    'C': ['A', 'F'],
    'D': ['B'],
    'E': ['B', 'F'],
    'F': ['C', 'E']
}

start = 'A'
goal = 'F'
path = bidirectional_bfs(graph, start, goal)
print("Path found:", path)
