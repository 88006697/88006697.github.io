"""
SYDE 572 Assignment 3 - Part 3
PCA on the Iris data with scikit-learn. The data is centred by PCA but
not scaled, since all 4 features are lengths in cm.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, LeaveOneOut
from part2 import load_iris, plot_classes, strip_plot, names

if __name__ == '__main__':
    x, y = load_iris()

    pca = PCA(n_components=4)
    z = pca.fit_transform(x)

    print('mean', pca.mean_)
    print('variance of each feature', x.var(axis=0, ddof=1).round(3))
    print('\nPCA axes (rows are PC1..PC4, columns are', names, ')')
    print(pca.components_.round(4))
    print('\neigenvalues of the covariance matrix', pca.explained_variance_.round(4))
    print('explained variance ratio', pca.explained_variance_ratio_.round(4))

    # major axis only
    fig, ax = plt.subplots(figsize=(7, 2.5))
    strip_plot(ax, z[:, 0], y)
    ax.set_xlabel('PC1')
    plt.tight_layout()
    plt.savefig('../media/p3_pc1.png', dpi=150)
    plt.close()

    # top 2
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_classes(ax, z[:, :2], y)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.legend()
    plt.tight_layout()
    plt.savefig('../media/p3_pc12.png', dpi=150)
    plt.close()

    # top 3
    fig = plt.figure(figsize=(6, 5.5))
    ax = fig.add_subplot(projection='3d')
    plot_classes(ax, z[:, :3], y)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_zlabel('PC3')
    ax.view_init(elev=20, azim=-60)
    ax.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig('../media/p3_pc123.png', dpi=150)
    plt.close()

    # same LOO 5-NN check as part 2
    print('\nLOO 5-NN errors (out of 150) using the top k PCs')
    for k in [1, 2, 3, 4]:
        acc = cross_val_score(KNeighborsClassifier(5), z[:, :k], y, cv=LeaveOneOut()).mean()
        print(k, round((1 - acc) * 150))
