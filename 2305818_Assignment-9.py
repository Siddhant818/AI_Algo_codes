import heapq
from collections import defaultdict

# -----------------------------
# Task Graph Definition
# -----------------------------
tasks = {
    "A": 3,
    "B": 2,
    "C": 4,
    "D": 2,
    "E": 3
}

dependencies = {
    "B": ["A"],
    "C": ["A"],
    "D": ["B", "C"],
    "E": ["C"]
}


# -----------------------------
# Helper Functions
# -----------------------------
def get_available_tasks(completed):
    """Return tasks whose dependencies are satisfied"""
    available = []
    for task in tasks:
        if task not in completed:
            deps = dependencies.get(task, [])
            if all(d in completed for d in deps):
                available.append(task)
    return available


def heuristic(remaining):
    """Simple admissible heuristic: sum of remaining durations"""
    return sum(tasks[t] for t in remaining)


# -----------------------------
# A* Scheduling
# -----------------------------
def astar_schedule():
    # priority queue: (f, g, completed_list, schedule)
    open_list = []
    start_state = (0, 0, tuple(), [])
    heapq.heappush(open_list, start_state)

    visited = set()

    while open_list:
        f, g, completed, schedule = heapq.heappop(open_list)
        completed_set = set(completed)

        # Goal check
        if len(completed_set) == len(tasks):
            return schedule, g

        state_key = tuple(sorted(completed))
        if state_key in visited:
            continue
        visited.add(state_key)

        available = get_available_tasks(completed_set)

        for task in available:
            new_completed = set(completed_set)
            new_completed.add(task)

            new_schedule = schedule + [task]
            new_g = g + tasks[task]

            remaining = set(tasks.keys()) - new_completed
            h = heuristic(remaining)
            new_f = new_g + h

            heapq.heappush(
                open_list,
                (new_f, new_g, tuple(sorted(new_completed)), new_schedule)
            )

    return None, None


# -----------------------------
# Greedy Scheduling
# -----------------------------
def greedy_schedule():
    completed = set()
    schedule = []
    total_time = 0

    while len(completed) < len(tasks):
        available = get_available_tasks(completed)

        # pick shortest duration task
        task = min(available, key=lambda t: tasks[t])

        schedule.append(task)
        completed.add(task)
        total_time += tasks[task]

    return schedule, total_time


# -----------------------------
# Run Comparison
# -----------------------------
astar_result, astar_time = astar_schedule()
greedy_result, greedy_time = greedy_schedule()

print("A* Schedule:", astar_result)
print("A* Total Time:", astar_time)

print("\nGreedy Schedule:", greedy_result)
print("Greedy Total Time:", greedy_time)
