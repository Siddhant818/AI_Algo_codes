import heapq

def uniform_cost_search(graph, start, goal):
    pq = []  
    heapq.heappush(pq, (0, start)) 
    
    visited = set()
    parent = {start: None}
    cost_so_far = {start: 0}

    while pq:
        current_cost, node = heapq.heappop(pq)

        if node == goal:
            break
        
        if node in visited:
            continue
        visited.add(node)

        for neighbor, weight in graph[node]:
            new_cost = current_cost + weight

            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                parent[neighbor] = node
                heapq.heappush(pq, (new_cost, neighbor))

    path = []
    curr = goal
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    path.reverse()

    return path, cost_so_far[goal]
