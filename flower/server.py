import flwr

import pandas as pd
import numpy as np
import sys
import time

from typing import Dict

from matrix_factorization import *
import utils


n_latent = 3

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

ratings = pd.read_csv("../data/movielens_cleaned_pivot.csv", index_col="client_id")
np_ratings = ratings.iloc[client_id].values.reshape(1, -1)

ratings_size = np_ratings.shape
utils.set_initial_params(model, ratings_size, n_latent)
params = utils.get_model_parameters(model)

start_time = time.time()


strategy = flwr.server.strategy.FedAdam(
        fraction_fit=0.3,
        min_available_clients=3,
        evaluate_fn=get_evaluate_fn(model),
        on_fit_config_fn=fit_round,
        initial_parameters=flwr.common.ndarrays_to_parameters(params),
    )
flwr.server.start_server(config=flwr.server.ServerConfig(num_rounds=10), server_address="0.0.0.0:9081",
                            strategy=strategy)

end_time = time.time()
elapsed_time = end_time - start_time
print("Elapsed time: {:.2f} seconds".format(elapsed_time))
