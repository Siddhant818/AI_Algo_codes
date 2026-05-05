import heapq

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def best_first_search(grid, start, treasure):
    rows, cols = len(grid), len(grid[0])
    visited = set()
    pq = []   
    heapq.heappush(pq, (manhattan(start, treasure), start, [start]))

    while pq:
        h, current, path = heapq.heappop(pq)

        if current in visited:
            continue
        visited.add(current)

        if current == treasure:
            return path, visited

        x, y = current
        directions = [(1,0), (-1,0), (0,1), (0,-1)]
        for dx, dy in directions:
            nx, ny = x + dx, y + dy

            if 0 <= nx < rows and 0 <= ny < cols and grid[nx][ny] != 1:
                next_cell = (nx, ny)
                if next_cell not in visited:
                    heapq.heappush(pq, (manhattan(next_cell, treasure), next_cell, path + [next_cell]))

    return None, visited
