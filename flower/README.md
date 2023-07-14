## Matrix Factorization

Matrix Factorization is a collaborative filtering technique used for recommender systems. It aims to factorize a user-item rating matrix into two lower-rank matrices representing user features and item features. By estimating missing values in the original matrix, it enables personalized recommendations.
The class has train and evaluate functions. The train can get latent features, steps, learning_rate and regularization coefficient as inputs which can be set by user.
RMSE is the metric of the MF class.

## Client
The `MFClient` represents the Flower's client side. It has 3 main functions;
- `get_parameters`: Retrieves parameters of the model
- `fit`: By using the parameters, trains the model
- `evaluate`: Evaluate the ratings with trained model calculations, RMSE

The user can pick a client id which must be in the range of target dataset.
The client can be initialized by typing the command below, after the server initialized;

```bash
python client.py client_id
```

## Server
In the server side, there should be a strategy for learning which is set `FedAvg`. To initialize the server, number of rounds, evaluation metrics, the minimum number of clients, fit round needs to be set.
The server can be started with test client id (`client_id`), by typing the command below;

```bash
python server.py client_id
```

## Federated Learning with Flower
The whole system consists of multiple clients and a server with a learning model & evaluation metrics. In this usage, Matrix Factorzation is detected as a collaborative filtering algorithm and RMSE for evaluation.
The `run.sh` will download the Movielens100k data and preprocess to get ratings dataset (users x movies). Afterwards, a splitted window will open; a server and 2 clients. Therefore you can observe the learning results of both clients and server.

In order to run the system with 2 clients, the command below can be typed;
- client1: first client
- client2: second client
- client_s: the client that will be used in the server for calculating error

```bash
./run.sh client1 client2 client_s
```
