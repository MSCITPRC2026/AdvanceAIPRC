
import random
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier

# Load Iris dataset
X, y = load_iris(return_X_y=True)

rs_scores = []

# Perform 15 random trials
for _ in range(15):

    params = {
        "n_estimators": random.randint(10, 100),
        "max_depth": random.randint(2, 10),
        "min_samples_split": random.randint(2, 10),
    }

    # Create Random Forest model
    model = RandomForestClassifier(**params, random_state=42)

    # Calculate accuracy using 3-fold cross-validation
    score = cross_val_score(model, X, y, cv=3).mean()

    rs_scores.append(score)

    print("Parameters:", params)
    print("Accuracy:", score)
    print("----------------------")

# Plot Random Search Progress
plt.figure(figsize=(8, 5))
plt.plot(rs_scores, marker='o')

plt.xlabel("Trial")
plt.ylabel("Accuracy")
plt.title("Random Search Optimization Progress")

plt.grid(True)
plt.show()

print("Random Search completed successfully!")
print("Best Accuracy:", max(rs_scores))
