import flwr
import utils
import pandas as pd
import numpy as np
import random

from matrix_factorization import *

n_latent = 5

model = MF(n_latent)

ratings = pd.read_csv("../data/movielens_cleaned_pivot_top10.csv", index_col="client_id")

ratings = ratings.head(1)
ratings_size = ratings.shape

np_ratings = ratings.to_numpy()

utils.set_initial_params(model, ratings_size, n_latent)

class MFClient(flwr.client.NumPyClient):
    def get_parameters(self, config):  # type: ignore
        return utils.get_model_parameters(model)

    def fit(self, parameters, config):  # type: ignore
        parameters = np.asarray(parameters)
        utils.set_model_params(model, parameters)
        model.train(np_ratings)
        return utils.get_model_parameters(model), len(model.user_features), {"accuracy": 10}

    def evaluate(self, parameters, config):  # type: ignore
        parameters = np.asarray(parameters)
        utils.set_model_params(model, parameters)
        e = model.evaluate(np_ratings)
        return e, len(model.user_features), {"accuracy": 10}

flwr.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=MFClient(),
    )