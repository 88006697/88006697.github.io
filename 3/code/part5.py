"""
SYDE 572 Assignment 3 - Part 5
ISOMAP with 3 nearest neighbours on the Iris data, compared with PCA.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import connected_components
from sklearn.manifold import Isomap
from sklearn.neighbors import kneighbors_graph, KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score, LeaveOneOut
from part2 import load_iris, plot_classes

if __name__ == '__main__':
    x, y = load_iris()

    # is the 3-NN graph connected?
    G = kneighbors_graph(x, 3, mode='distance')
    n, comp = connected_components(G, directed=False)
    print('3-NN graph components:', n)
    for c in range(n):
        print('  component', c, 'size', (comp == c).sum(), 'classes', np.bincount(y[comp == c], minlength=3))

    # sklearn joins the components with the shortest edge between them
    a = np.where(comp == 0)[0]
    b = np.where(comp == 1)[0]
    D = np.linalg.norm(x[a][:, None, :] - x[b][None, :, :], axis=2)
    i, j = np.unravel_index(D.argmin(), D.shape)
    print('closest pair: row', a[i] + 1, x[a[i]], 'and row', b[j] + 1, x[b[j]], 'distance', round(D[i, j], 3))

    iso = Isomap(n_neighbors=3, n_components=2)
    z_iso = iso.fit_transform(x)
    z_pca = PCA(n_components=2).fit_transform(x)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_classes(ax, z_iso, y)
    ax.set_xlabel('ISOMAP 1')
    ax.set_ylabel('ISOMAP 2')
    ax.legend()
    plt.tight_layout()
    plt.savefig('../media/p5_isomap.png', dpi=150)
    plt.close()

    # classification: LOO 5-NN on each 2D embedding, same check as parts 2 and 3
    print('\nLOO 5-NN errors (out of 150)')
    for name, z in [('PCA 2D', z_pca), ('ISOMAP 2D', z_iso), ('original 4D', x)]:
        acc = cross_val_score(KNeighborsClassifier(5), z, y, cv=LeaveOneOut()).mean()
        print(name, round((1 - acc) * 150))

    # spread of each class in the ISOMAP plot vs the gap between classes
    print('\nclass centres in ISOMAP coordinates')
    for c in range(3):
        print(c, z_iso[y == c].mean(axis=0).round(2), 'std', z_iso[y == c].std(axis=0).round(2))
