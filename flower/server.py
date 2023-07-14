import flwr

import pandas as pd
import numpy as np
import sys

from matrix_factorization import *
import utils

from typing import Dict

n_latent = 5

client_id = sys.argv[1]

try:
    client_id = int(client_id)
except ValueError:
    print("Invalid client id is passed.")

def fit_round(server_round: int) -> Dict:
    """Send round number to client."""
    return {"server_round": server_round}

def get_evaluate_fn(model: MF):
    """Return an evaluation function for server-side evaluation."""

    # Load test data here to avoid the overhead of doing it in `evaluate` itself
    ratings = pd.read_csv("../data/movielens_cleaned_pivot_top10.csv", index_col="client_id")

    client_s = ratings.iloc[client_id]
    np_ratings = client_s.to_numpy()

    # The `evaluate` function will be called after every round
    def evaluate(server_round, parameters: flwr.common.NDArrays, config):
        # Update model with the latest parameters
        parameters = np.asarray(parameters)
        utils.set_model_params(model, parameters)
        e = model.evaluate(np_ratings)
        print("The error is; ", e)
        return e, {}

    return evaluate

model = MF(n_latent)
flwr.server.start_server(config=flwr.server.ServerConfig(num_rounds=10))
strategy = flwr.server.strategy.FedAvg(
        min_available_clients=2,
        evaluate_fn=get_evaluate_fn(model),
        on_fit_config_fn=fit_round,
    )
