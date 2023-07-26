import flwr
import utils
import pandas as pd
import numpy as np
import time
import sys

from matrix_factorization import *

class MFClient(flwr.client.NumPyClient):
    def __init__(self, model, results, ratings):
        self.model = model
        self.results = results
        self.ratings = ratings

    def get_parameters(self, config):  # type: ignore
        return utils.get_model_parameters(self.model)

    def fit(self, parameters, config):  # type: ignore
        parameters = np.asarray(parameters)
        utils.set_model_params(self.model, parameters)
        self.model.train(self.ratings)
        return utils.get_model_parameters(self.model), len(self.model.user_features), {}

    def evaluate(self, parameters, config):  # type: ignore
        parameters = np.asarray(parameters)
        utils.set_model_params(self.model, parameters)
        e = self.model.evaluate(self.ratings)
        print("Evaluation result is: ", e)
        self.results.append(e)
        return e, len(self.model.user_features), {}
        
def start_client(client_id):
    n_latent = 3

    model = MF(n_latent)

    ratings = pd.read_csv("../data/movielens_cleaned_pivot.csv", index_col="client_id")

    np_ratings = ratings.iloc[client_id].values.reshape(1, -1)
    ratings_size = np_ratings.shape

    utils.set_initial_params(model, ratings_size, n_latent)

    results = []

    start_time = time.time()
    flwr.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=MFClient(model, results, np_ratings),
    )

    end_time = time.time()
    elapsed_time = end_time - start_time
    
    return elapsed_time, results


if __name__ == "__main__":
    client_id = sys.argv[1]

    try:
        client_id = int(client_id)
    except ValueError:
        print("Invalid client id is passed.")

    elapsed_time, results = start_client(client_id)

    print("Elapsed time: {:.2f} seconds".format(elapsed_time))

    print(results)