import numpy as np
import matplotlib.pyplot as plt


X = np.array([
    [150, 50],
    [160, 55],
    [170, 65],
    [180, 80],
    [190, 90]
])


plt.scatter(X[:,0], X[:,1])
plt.xlabel("Height (cm)")
plt.ylabel("Weight (kg)")
plt.title("Height vs Weight")
plt.grid()
plt.show()


# Mean centering
X_centered = X - np.mean(X, axis=0)

# Covariance
cov = np.cov(X_centered.T)

# Eigen decomposition
eigenvalues, eigenvectors = np.linalg.eig(cov)

# Sort
idx = np.argsort(eigenvalues)[::-1]
eigenvectors = eigenvectors[:, idx]

# Projection
X_pca = X_centered @ eigenvectors[:,0]



#Visualize PCA Direction
plt.scatter(X_centered[:,0], X_centered[:,1])

plt.arrow(
    0, 0,
    eigenvectors[0,0]*5,
    eigenvectors[1,0]*5,
    color='red',
    width=0.5
)

plt.title("PCA Direction (Height-Weight)")
plt.grid()
plt.show()

