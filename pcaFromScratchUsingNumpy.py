import numpy as np

# Dataset
X = np.array([
    [2, 6, 50],
    [3, 7, 55],
    [4, 8, 65],
    [5, 8, 70],
    [6, 9, 80],
    [7, 10, 85]
])

# Step 1: Mean center
X_meaned = X - np.mean(X, axis=0)

# Step 2: SVD
U, S, Vt = np.linalg.svd(X_meaned, full_matrices=False)

# Step 3: Select k components
k = 2
W = Vt[:k].T

# Step 4: Project data
X_reduced = X_meaned @ W

print(X_reduced)
