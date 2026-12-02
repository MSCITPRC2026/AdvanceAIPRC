
import random
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Load dataset
X, y = load_iris(return_X_y=True)

# ---- Evolutionary Algorithm ----
def mutate(params):
    if random.random() < 0.3:
        params["n_estimators"] = random.randint(10, 100)

    if random.random() < 0.3:
        params["max_depth"] = random.randint(2, 10)

    if random.random() < 0.3:
        params["min_samples_split"] = random.randint(2, 10)

    return params

# Initialize population
population = [
    {
        "n_estimators": random.randint(10, 100),
        "max_depth": random.randint(2, 10),
        "min_samples_split": random.randint(2, 10),
    }
    for _ in range(8)
]

ea_scores = []

# Run Evolutionary Algorithm
for gen in range(10):
    scored = []

    for individual in population:
        model = RandomForestClassifier(**individual, random_state=42)
        score = cross_val_score(model, X, y, cv=3).mean()

        scored.append((score, individual))
        ea_scores.append(score)

    # Sort individuals by accuracy
    scored.sort(reverse=True, key=lambda x: x[0])

    # Select top 4 survivors
    survivors = [ind for _, ind in scored[:4]]

    # Generate new children
    children = []

    for _ in range(4):
        parent = random.choice(survivors).copy()
        child = mutate(parent)
        children.append(child)

    population = survivors + children

# ---- Plot EA Progress ----
plt.figure(figsize=(8, 5))
plt.plot(ea_scores, marker='o')
plt.xlabel("Evaluation")
plt.ylabel("Accuracy")
plt.title("Evolutionary Algorithm Optimization Progress")
plt.grid(True)
plt.show()

print("Evolutionary Algorithm completed successfully!")
print("Best Accuracy:", max(ea_scores))
