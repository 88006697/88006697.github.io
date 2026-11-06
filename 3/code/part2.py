"""
SYDE 572 Assignment 3 - Part 2
Marginal views of the Iris data (UCI iris.data): every single feature,
every pair of features and every set of 3 features.
"""

import itertools
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, LeaveOneOut

names =['sepal length', 'sepal width', 'petal length', 'petal width']
classes = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
labels = ['setosa', 'versicolor', 'virginica']


def load_iris(fname='iris.data'):
    x = []
    y = []
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if line == '':
                continue
            parts = line.split(',')
            x.append([float(v) for v in parts[:4]])
            y.append(classes.index(parts[4]))
    return np.array(x), np.array(y)


# black and white markers for the 3 classes
def plot_classes(ax, pts, y):
    for c in range(3):
        p = pts[y == c]
        if c == 0:
            ax.scatter(*p.T, marker='o', facecolors='none', edgecolors='k', s=18, label=labels[c])
        elif c == 1:
            ax.scatter(*p.T, marker='x', c='k', s=18, label=labels[c])
        else:
            ax.scatter(*p.T, marker='^', c='0.6', s=18, label=labels[c])


def strip_plot(ax, v, y):
    # 1D projection, each class on its own row with a little jitter
    rng = np.random.RandomState(0)
    jit = rng.uniform(-0.15, 0.15, len(v))
    plot_classes(ax, np.column_stack([v, y + jit]), y)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.5, 2.5)


if __name__ == '__main__':
    x, y = load_iris()
    print('data', x.shape)

    print('\nfeature ranges (cm) per class: min max')
    for j in range(4):
        print(names[j])
        for c in range(3):
            print('  ', labels[c], x[y == c, j].min(), x[y == c, j].max())

    # 1 feature
    fig, axs = plt.subplots(2, 2, figsize=(9, 5))
    for j in range(4):
        ax = axs.flat[j]
        strip_plot(ax, x[:, j], y)
        ax.set_xlabel(names[j] + ' (cm)')
    plt.tight_layout()
    plt.savefig('../media/p2_1feature.png', dpi=150)
    plt.close()

    # 2 features
    pairs = list(itertools.combinations(range(4), 2))
    fig, axs = plt.subplots(2, 3, figsize=(11, 7))
    for k, (i, j) in enumerate(pairs):
        ax = axs.flat[k]
        plot_classes(ax, x[:, [i, j]], y)
        ax.set_xlabel(names[i] + ' (cm)')
        ax.set_ylabel(names[j] + ' (cm)')
    axs.flat[0].legend()
    plt.tight_layout()
    plt.savefig('../media/p2_2features.png', dpi=150)
    plt.close()

    # 3 features
    triples = list(itertools.combinations(range(4), 3))
    fig = plt.figure(figsize=(10, 9))
    for k, (i, j, l) in enumerate(triples):
        ax = fig.add_subplot(2, 2, k + 1, projection='3d')
        plot_classes(ax, x[:, [i, j, l]], y)
        ax.set_xlabel(names[i], fontsize=8)
        ax.set_ylabel(names[j], fontsize=8)
        ax.set_zlabel(names[l], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=10, azim=-60)
    fig.axes[0].legend(loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig('../media/p2_3features.png', dpi=150)
    plt.close()

    # how well each subset separates the classes:
    # leave-one-out 5-NN, number of misclassified points out of 150
    print('\nLOO 5-NN errors (out of 150) for each subset of features')
    for r in [1, 2, 3, 4]:
        for s in itertools.combinations(range(4), r):
            acc = cross_val_score(KNeighborsClassifier(5), x[:, list(s)], y, cv=LeaveOneOut()).mean()
            print([names[i] for i in s], round((1 - acc) * 150))
