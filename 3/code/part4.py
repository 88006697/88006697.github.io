"""
SYDE 572 Assignment 3 - Part 4
Variance explained by the first k PCs, from the Frobenius norm of the
centred data matrix and of the reconstruction error.
"""

import numpy as np
from sklearn.decomposition import PCA
from part2 import load_iris

if __name__ == '__main__':
    x, y = load_iris()
    xc = x - x.mean(axis=0)          # centred data, 150 x 4

    pca = PCA(n_components=4).fit(x)
    W = pca.components_.T            # 4 x 4, columns are the PCs

    total = np.linalg.norm(xc, 'fro') ** 2
    print('||Xc||_F^2 =', round(total, 4))
    print('total variance = ||Xc||_F^2 / (n-1) =', round(total / (len(x) - 1), 4))

    print('\nk, ||Xc - Xhat||_F^2, variance explained = 1 - ||Xc - Xhat||_F^2 / ||Xc||_F^2')
    for k in [1, 2, 3, 4]:
        Wk = W[:, :k]
        xhat = xc @ Wk @ Wk.T
        err = np.linalg.norm(xc - xhat, 'fro') ** 2
        print(k, round(err, 4), round(1 - err / total, 4))

    print('\nsklearn cumulative explained_variance_ratio_', np.cumsum(pca.explained_variance_ratio_).round(4))
