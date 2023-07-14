import numpy as np
from matrix_factorization import *
from typing import Tuple, Union, List

MFParams = Union[Tuple[np.ndarray], Tuple[np.ndarray]]

def get_model_parameters(model: MF) -> MFParams:
    params = [model.item_features]
    return params

def set_model_params(model: MF, params: MFParams) -> MF:
    """Sets the parameters of a Matrix Factorization model."""
    model.item_features = params
    return model

def set_initial_params(model: MF, size, latent_features):
    """Sets initial parameters as zeros Required since model params are
    uninitialized until model.fit is called.
    """
    user_features = np.random.rand(size[0], latent_features)
    item_features = np.random.rand(latent_features, size[1])

    print("Initial user features; ", user_features)
    print("Initial item features; ", item_features)

    model.user_features = user_features
    model.item_features = item_features
