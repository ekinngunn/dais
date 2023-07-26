import numpy as np

class MF:
    user_features: np.ndarray
    item_features: np.ndarray

    def __init__(self, latent_features, steps=500, learning_rate=0.0002, regularization=0.02):
        self.latent_features = latent_features
        self.steps = steps
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.user_features = None
        self.item_features = None

    def train(self, ratings):        
        movie_features = self.item_features[0]

        for step in range(self.steps):
            for i in range(len(ratings)):
                for j in range(len(ratings[i])):
                    if ratings[i][j] > 0:
                        error = ratings[i][j] - np.dot(self.user_features[i, :], movie_features[:, j])
                        for k in range(self.latent_features):
                            self.user_features[i][k] += self.learning_rate * (
                                2 * error * movie_features[k][j] - self.regularization * self.user_features[i][k]
                            )

                            movie_features[k][j] += self.learning_rate * (
                                2 * error * self.user_features[i][k] - self.regularization * movie_features[k][j]
                            )

            rmse = self.evaluate(ratings)

            if rmse < 0.01:
                break

        self.user_features = self.user_features
        self.item_features = movie_features

        return self.user_features, self.item_features

    def evaluate(self, ratings):
        movie_features = self.item_features[0]
        total_error = 0
        for i in range(len(ratings)):
            for j in range(len(ratings[i])):
                if ratings[i][j] > 0:
                    error = ratings[i][j] - np.dot(self.user_features[i, :], movie_features[:, j])
                    total_error += pow(error, 2)
        rmse = np.sqrt(total_error / np.count_nonzero(ratings))
        return rmse

    def mae_evaluate(self, ratings):
        movie_features = self.item_features[0]
        total_error = 0
        total_ratings = 0
        for i in range(len(ratings)):
            for j in range(len(ratings[i])):
                if ratings[i][j] > 0:
                    error = ratings[i][j] - np.dot(self.user_features[i, :], movie_features[:, j])
                    total_error += abs(error)
                    total_ratings += 1
        mae = total_error / total_ratings
        return mae
