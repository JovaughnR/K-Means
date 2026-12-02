import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

class KMeans:
   def __init__(self, K, tol=1e-4, max_iteration=200):
      self.K = K
      self.TOLERANCE = tol
      self.MAX_ITERATION = max_iteration

   def centroids_init(self, X: np.ndarray):
      n_samples = X.shape[0]
      indices = np.random.choice(
         n_samples,
         size=self.K,
         replace=False
      )
      self.centroids = X[indices].copy()

   def fit(self, X: np.ndarray):
      self.X = X
      self.centroids_init(self.X)

      for _ in range(self.MAX_ITERATION):
         centroids = self.centroids
         differences = X[:, np.newaxis, :] - centroids

         distances = np.sqrt(np.sum(
            np.square(differences), axis=2
         ))
         self.assignments = np.argmin(distances, axis=1)

         new_centroids = np.array([
            X[self.assignments == k].mean(axis=0)
            if np.any(self.assignments == k) 
            else self.centroids[k]
            for k in range(self.K)
         ])

         centroid_shifts = np.linalg.norm(
            new_centroids - centroids, axis=1
         )

         if np.all(centroid_shifts <= self.TOLERANCE):
            self.centroids = new_centroids
            break

         self.centroids = new_centroids

      else:
         print('Maximum iteration reached without converging')
         

   def wcss(self):
      differences = self.centroids[self.assignments] - self.X
      return np.sum(np.square(differences))

   def best_wcss(self, X, k, restarts=10):
      scores = []
      for _ in range(restarts):
         trial = KMeans(
            K=k,
            tol=self.TOLERANCE,
            max_iteration=self.MAX_ITERATION
         )

         trial.fit(X)
         scores.append(trial.wcss())

      return round(min(scores), 3)

   def elbow_plot(self, nk, figsize=(8, 4)):
      y_values = []
      x_values = np.arange(1, min(nk, self.X.shape[0] + 1))

      for k in x_values:
         score = self.best_wcss(X=self.X, k=k)
         y_values.append(score)

      _, ax = plt.subplots(figsize=figsize)

      ax.plot(
            x_values,
            y_values,
            marker='o',
            label='WCSS'
      )

      ax.set_title('Elbow Method')
      ax.set_xlabel('Number of Clusters (K)')
      ax.set_ylabel('Within-Cluster Sum of Squares')
      ax.legend()
      ax.grid(True)

      plt.show()

   def cluster_plot(self, figsize=(8, 4)):
      _, ax = plt.subplots(figsize=figsize)

      for k in range(self.K):
            cluster = self.X[self.assignments == k]

            ax.scatter(
               cluster[:, 0],
               cluster[:, 1],
               label=f'Cluster {k + 1}'
            )

      ax.scatter(
            self.centroids[:, 0],
            self.centroids[:, 1],
            color='red',
            marker='X',
            s=150,
            label='Centroids'
      )

      ax.set_title('K-Means Clustering')
      ax.set_xlabel('Feature 1')
      ax.set_ylabel('Feature 2')
      ax.legend()
      ax.grid(True)

      plt.show()



if __name__ == "__main__":
   CLUSTERS = 2
   X = np.array([
      [ 1,  2],
      [ 2,  3],
      [ 3,  3],
      [ 7,  7],
      [ 8,  8],
      [ 9,  8],
      [ 10, 9]
   ], dtype=float)


   model = KMeans(K=CLUSTERS)
   
   def print_best_wcss(stop=6):
      SP = 11
      print(f'\n| K |    WCSS    |')
      print('|---|------------|')

      for k in range(1, stop):
         best_wcss = model.best_wcss(X,k)
         sp = SP - len(str(best_wcss))
         print(f"| {k}{' '*len(str(k))}| {best_wcss}{' '*sp}|")

      print('|----------------|')

   print_best_wcss()

   model.fit(X)
   model.elbow_plot(nk=6)
   model.cluster_plot()