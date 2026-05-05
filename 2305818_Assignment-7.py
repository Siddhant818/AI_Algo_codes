from collections import deque
import heapq

# ------------------ GAME UTILITIES ------------------

def check_winner(board):
    wins = [
        (0,1,2), (3,4,5), (6,7,8),
        (0,3,6), (1,4,7), (2,5,8),
        (0,4,8), (2,4,6)
    ]
    for a, b, c in wins:
        if board[a] == board[b] == board[c] and board[a] != ' ':
            return board[a]
    return None

def is_full(board):
    return ' ' not in board

def get_moves(board):
    return [i for i in range(9) if board[i] == ' ']

# ------------------ BFS SEARCH ------------------

def bfs(board):
    queue = deque([(board, True)])

    while queue:
        state, is_ai = queue.popleft()
        winner = check_winner(state)

        if winner == 'X':
            return 1
        if winner == 'O':
            return -1
        if is_full(state):
            return 0

        for move in get_moves(state):
            new_state = state[:]
            new_state[move] = 'X' if is_ai else 'O'
            queue.append((new_state, not is_ai))

    return 0

# ------------------ DFS SEARCH ------------------

def dfs(board, is_ai):
    winner = check_winner(board)

    if winner == 'X':
        return 1
    if winner == 'O':
        return -1
    if is_full(board):
        return 0

    scores = []
    for move in get_moves(board):
        new_state = board[:]
        new_state[move] = 'X' if is_ai else 'O'
        scores.append(dfs(new_state, not is_ai))

    return max(scores) if is_ai else min(scores)

# ------------------ A* SEARCH ------------------

def heuristic(board):
    score = 0
    wins = [
        (0,1,2), (3,4,5), (6,7,8),
        (0,3,6), (1,4,7), (2,5,8),
        (0,4,8), (2,4,6)
    ]
    for a, b, c in wins:
        line = [board[a], board[b], board[c]]
        if line.count('X') == 2 and line.count(' ') == 1:
            score += 10
        if line.count('O') == 2 and line.count(' ') == 1:
            score -= 10
    return score

def astar(board):
    pq = []
    heapq.heappush(pq, (-heuristic(board), board, True))

    while pq:
        _, state, is_ai = heapq.heappop(pq)
        winner = check_winner(state)

        if winner == 'X':
            return 1
        if winner == 'O':
            return -1
        if is_full(state):
            return 0

        for move in get_moves(state):
            new_state = state[:]
            new_state[move] = 'X' if is_ai else 'O'
            cost = heuristic(new_state)
            heapq.heappush(pq, (-cost, new_state, not is_ai))

    return 0

# ------------------ TEST ------------------

initial_board = [' '] * 9
print("BFS Result:", bfs(initial_board))
print("DFS Result:", dfs(initial_board, True))
print("A* Result:", astar(initial_board))

