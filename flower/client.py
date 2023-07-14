import flwr
import utils
import pandas as pd
import numpy as np
import sys

from matrix_factorization import *

n_latent = 5

client_id = sys.argv[1]
try:
    client_id = int(client_id)
except ValueError:
    print("Invalid client id is passed.")

model = MF(n_latent)

ratings = pd.read_csv("../data/movielens_cleaned_pivot_top10.csv", index_col="client_id")

np_ratings = ratings.iloc[client_id].values.reshape(1, -1)
ratings_size = np_ratings.shape

utils.set_initial_params(model, ratings_size, n_latent)

class MFClient(flwr.client.NumPyClient):
    def get_parameters(self, config):  # type: ignore
        return utils.get_model_parameters(model)

    def fit(self, parameters, config):  # type: ignore
        parameters = np.asarray(parameters)
        utils.set_model_params(model, parameters)
        model.train(np_ratings)
        return utils.get_model_parameters(model), len(model.user_features), {}

    def evaluate(self, parameters, config):  # type: ignore
        parameters = np.asarray(parameters)
        utils.set_model_params(model, parameters)
        e = model.evaluate(np_ratings)
        print("Evaluation result is: ", e)
        return e, len(model.user_features), {}

flwr.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=MFClient(),
    )
