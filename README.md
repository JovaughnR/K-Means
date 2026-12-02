# K-Means Clustering From Scratch (NumPy only)

K-Means clustering implemented from scratch with **only NumPy** (plus Matplotlib for plotting). I worked the algorithm out by hand first (distances, assignments, new centroids, within-cluster sum of squares), then turned each step into vectorised code.

K-Means is an **unsupervised** algorithm: it gets data with no labels and groups the points into `K` clusters, so that points in the same cluster are close together.

![K-Means result on the demo data](kmeans_demo.png)

## Features

- Picks the starting centroids at random from the data points
- Computes every point-to-centroid distance at once with NumPy broadcasting (no Python loop over points)
- Stops when the centroids stop moving (tolerance) or after a maximum number of iterations
- Keeps the old centroid if a cluster ends up empty
- Computes the **WCSS** (within-cluster sum of squares), used to compare runs and to choose `K`
- Plots the clusters and centroids for 2-D data

## Project structure

```
.
├── kmeans.py                   # the KMeans class and a small demo
├── kmeans_working.jpeg         # hand-worked maths
└── kmeans_demo.png             # plot of the demo result
```

## Requirements

```bash
pip install numpy matplotlib
```

## Quick start

```python
import numpy as np
from kmeans import KMeans

np.random.seed(0)          # starting centroids are random, so fix the seed for repeatable results

X = np.array([
   [ 1,  2],
   [ 2,  3],
   [ 3,  3],
   [ 7,  7],
   [ 8,  8],
   [ 9,  8],
   [10,  9]
], dtype=float)

n_samples, n_features = X.shape

model = KMeans(K=2, n_samples=n_samples)
model.fit()

print(model.centroids)
print(model.assignments)
print(model.wcss())

model.visualize_clusters()
```

Output:

```
Converged after 2 iterations
[[8.5        8.        ]
 [2.         2.66666667]]
[1 1 1 0 0 0 0]
9.666666666666666
```

The two groups are found correctly: the three points near the origin and the four points near `(8.5, 8)`. Which group gets the label `0` or `1` depends on the random start, so the numbering can change between runs.

## API

### `KMeans(K, n_samples, tol=1e-4, max_iteration=200)`

| Argument        | Meaning                                                              |
| --------------- | -------------------------------------------------------------------- |
| `K`             | Number of clusters                                                   |
| `tol`           | Stop when every centroid moves by no more than this in one iteration |
| `max_iteration` | Upper limit on the number of iterations                              |

| Attribute     | Description                                                                       |
| ------------- | --------------------------------------------------------------------------------- |
| `centroids`   | Array of shape `(K, n_features)` with the current centroids                       |
| `assignments` | Array of shape `(n_samples,)` with the cluster index of each point (set by `fit`) |

| Method                         | Description                                                     |
| ------------------------------ | --------------------------------------------------------------- |
| `fit(X)`                       | Run the algorithm until it converges or reaches `max_iteration` |
| `wcss()`                       | Within-cluster sum of squares of the current clustering         |
| `best_wcss(X, K, restarts=10)` | Runs multiple random initialisations and returns the lowest.    |
| `cluster_plot(figsize=(8, 4))` | Scatter plot of the clusters and centroids (first two features) |

## How it works

For `n` points `x₁ … xₙ` and `K` centroids `c₁ … c_K`:

**1. Initialise.** Choose `K` distinct data points at random as the starting centroids.

**2. Measure the distance from every point to every centroid.**

```
d(i, k) = √( (xᵢ − cₖ)ᵀ (xᵢ − cₖ) )
```

In 2-D this is Pythagoras: `√((cₖₓ − xᵢ)² + (cₖᵧ − yᵢ)²)`. The result is an `n × K` distance matrix `D`, one row per point and one column per centroid.

**3. Assign each point to its nearest centroid.**

```
assignment(i) = argmin over k of d(i, k)
```

Each row of `D` is compared across its columns, and the column with the smallest distance wins.

**4. Move each centroid to the mean of its cluster.**

```
μₖ = (1/|Kₖ|) ∑ x       over the points x assigned to cluster k
cₖ = μₖ
```

**5. Repeat steps 2 to 4** until no centroid moves by more than `tol`, or `max_iteration` is reached.

**6. Measure the quality with the within-cluster sum of squares.**

```
SSₖ  = ∑ ‖ x − cₖ ‖²       over the points in cluster k
WCSS = SS₁ + SS₂ + … + SS_K
```

A smaller WCSS means tighter clusters. Both the assignment step and the update step can only keep WCSS the same or lower it, which is why the algorithm settles down.

### How the code does it

```python
differences = X[:, np.newaxis, :] - centroids      # shape (n, K, n_features)
distances = np.sqrt(np.sum(np.square(differences), axis=2))   # shape (n, K)
assignments = np.argmin(distances, axis=1)         # shape (n,)
```

Inserting a new axis lets NumPy subtract every centroid from every point in one step, which gives the whole distance matrix without a loop.

## The hand-worked maths

![K-Means by hand](kmeans_working.jpeg)

> In the notes, `n` and `m` are the sizes of cluster 1 and cluster 2, and each distance column is drawn as if it were split into the clusters. In the steps above, `n` is the total number of points and `K` the number of clusters, and it is the **points** (the rows of `D`) that are assigned to a cluster by comparing their distances.

## Choosing K

`K` is not learned, you choose it. A common method is the **elbow method**: run the algorithm for several values of `K`, plot the WCSS, and pick the point where adding another cluster stops helping much. Because the start is random, run each `K` a few times and keep the lowest WCSS:

```python
def print_best_wcss(stop=6):
   print(f'\n| K |   WCSS  |')
   print('|---|---------|')
   for k in range(1, stop):
      best_wcss = model.best_wcss(X,k)
      print(f'| {k} | {best_wcss}   |')
   print('|_____________|')

print_best_wcss()
```

For the demo data:

| K                | WCSS    |
| ---------------- | ------- |
| 1                | 130.857 |
| 2                | 9.667   |
| 3                | 4.667   |
| 4                | 3.0     |
| 5                | 1.0     |
| ---------------- |

The big drop is from 1 to 2 clusters and the curve flattens after that, so `K = 2` is the elbow. With only 7 points this is just an illustration.

I also checked on a 4-blob dataset that WCSS never increases from one iteration to the next.

## Notes and limitations

- **The start matters.** K-Means only finds a _local_ minimum. In a test with four well-separated blobs (120 points), about 40% of 300 random starts ended with a WCSS more than 1% above the best one, and the worst was about 7 times higher. Run several times and keep the lowest WCSS, or use a smarter start such as k-means++.
- **You must choose `K`.**
- **Scale matters.** Distances are Euclidean, so a feature with large units dominates. Standardise your features first if they are on different scales.
- **Shape assumptions.** K-Means works best on roughly round clusters of similar size, and outliers can drag a centroid away.
- **Not converged is silent.** If `max_iteration` is reached first, nothing is printed.
- **`fit(X)` continues from the current centroids.** Calling it a second time does not start again from new random centroids.
- **`cluster_plot` plots only the first two features.**

## Possible improvements

- [ ] k-means++ initialisation
- [ ] add a `predict(X_new)` method
- [ ] Plot higher-dimensional data by reducing it with my [PCA](https://github.com/JovaughnR/Principal-Component-Analysis) first

## Author

**Jovaughn Rose**
GitHub: [jovaughnR](https://github.com/jovaughnR)
