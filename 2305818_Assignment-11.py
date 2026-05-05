import random
import matplotlib.pyplot as plt

# Objective function to maximize
def f(x):
    return -x**2 + 10*x + 5


# Hill Climbing Algorithm
def hill_climbing(start, step=0.1, max_iter=1000):
    current = start
    path = [current]

    for _ in range(max_iter):
        left = current - step
        right = current + step

        current_val = f(current)
        left_val = f(left)
        right_val = f(right)

        # Choose better neighbor
        if left_val > current_val:
            current = left
        elif right_val > current_val:
            current = right
        else:
            break  # local maximum reached

        path.append(current)

    return current, f(current), path


# Run Hill Climbing
start_x = random.uniform(-10, 10)
best_x, best_val, path = hill_climbing(start_x)

print("Start x:", start_x)
print("Optimal x:", best_x)
print("Maximum value:", best_val)


# Visualization
x_vals = [i/10 for i in range(-50, 150)]
y_vals = [f(x) for x in x_vals]

plt.figure()
plt.plot(x_vals, y_vals)
plt.scatter(path, [f(x) for x in path])
plt.title("Hill Climbing Optimization Path")
plt.show()
