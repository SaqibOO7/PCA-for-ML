import numpy as np
import matplotlib.pyplot as plt


X = np.array([
    [2, 1],
    [3, 2],
    [4, 3],
    [5, 4]
])



#Original data graph
plt.scatter(X[:,0], X[:,1])
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Original Data")
plt.grid()
plt.show()


#Step 1-> Mean Centering
mean = np.mean(X, axis=0)
X_centered = X - mean

print("Mean:", mean)
print("Centered Data:\n", X_centered)

#Ploting centered mean Data
plt.scatter(X_centered[:,0], X_centered[:,1])
plt.axhline(0)
plt.axvline(0)
plt.title("Mean Centered Data")
plt.grid()
plt.show()


#Step 2-> Covariance Matrix
cov_matrix = np.cov(X_centered.T)
print("Covariance Matrix:\n", cov_matrix)


#Step 3-> EigenValues and EigenVectors
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

print("Eigenvalues:\n", eigenvalues)
print("Eigenvectors:\n", eigenvectors)



#Step 4 -> Visualize Principal Directions
plt.scatter(X_centered[:,0], X_centered[:,1])

for i in range(2):
    plt.arrow(
        0, 0,
        eigenvectors[0,i] * eigenvalues[i],
        eigenvectors[1,i] * eigenvalues[i],
        color='red',
        width=0.02
    )

plt.title("Principal Components")
plt.grid()
plt.show()



#Step 5-> Sort Eigenvalues (IMPORTANT)
idx = np.argsort(eigenvalues)[::-1]
eigenvectors = eigenvectors[:, idx]
eigenvalues = eigenvalues[idx]


#Step 6-> Project Data onto First Principal Component (1D)
PC1 = eigenvectors[:, 0]
X_pca = X_centered @ PC1

print("1D PCA Projection:\n", X_pca)


#Visualize Projection
plt.scatter(X_pca, np.zeros_like(X_pca))
plt.xlabel("Principal Component 1")
plt.title("Data After PCA (1D)")
plt.grid()
plt.show()


#Explained Variance Ratio
explained_variance = eigenvalues / np.sum(eigenvalues)
print("Explained Variance Ratio:", explained_variance)


