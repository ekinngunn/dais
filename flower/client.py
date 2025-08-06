import flwr
import utils
import pandas as pd
import numpy as np
import time
import sys
import requests

from matrix_factorization import *


def integrateYggio(movie,emotion, yggioSecret):

    secret="VESDAIS-00"+yggioSecret

    url = "https://staging.yggio.net/http-push/generic"  # target URL
    data = {
        "secret": secret,
        "recommendation": movie ,
        "emotion" : emotion
    }

    try:
    # Perform the HTTPS POST request
        response = requests.post(url, json=data, verify=True)

    # Check if the request was successful
        response.raise_for_status()  # Raise an HTTPError for bad responses (4xx and 5xx)

    # Print the response from the server
        print("Status Code:", response.status_code)
        print("Response Body:", response.json())

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")  # Handle HTTP errors
    except Exception as err:
        print(f"Other error occurred: {err}")  # Handle other errors

def getYggioEmotion():

    #url = "https://staging.yggio.net/http-push/generic"

    # Replace with actual details
    base_url = "https://staging.yggio.net/api/devices/6764131ed9d66cab0a757c0e/data"
    headers = {
        "Authorization": "Bearer: dais_1234",
        "Content-Type": "application/json"
    }
    params = {
        "from": "2024-12-19T12:35:42.200Z",
        "to": "2024-12-24T14:03:18.205Z",
        "limit": 100
    }

    response = requests.get(base_url, headers=headers, params=params)
    print(response.text)
    if response.status_code == 200:
        data = response.json()
        print("Device Data:", data)
    else:
        print("Error:", response.status_code, response.text)

def top_rated_movies_by_emotion(df, emotion, top_n=10):
    # Filter DataFrame based on user's emotion
    filtered_df = df[df['movie_emotions'] == emotion]

    # Sort the filtered DataFrame by movie_ratings column in descending order and get top_n rows
    top_movies = filtered_df.sort_values(by='movie_ratings', ascending=False).head(top_n)

    return top_movies['movie_names']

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
        # print("Evaluation result is: ", e)
        self.results.append(e)
        return e, len(self.model.user_features), {}
        
def start_client(client_id, emotion):
    n_latent = 3

    model = MF(n_latent)

    ratings = pd.read_csv("../data/movielens_cleaned_pivot.csv", index_col="client_id")

    np_ratings = ratings.iloc[client_id].values.reshape(1, -1)
    ratings_size = np_ratings.shape

    utils.set_initial_params(model, ratings_size, n_latent)

    results = []

    start_time = time.time()
    flwr.client.start_numpy_client(
        server_address="10.135.6.209:9081",
        client=MFClient(model, results, np_ratings),
    )

    end_time = time.time()
    elapsed_time = end_time - start_time

    last_ratings = np.dot(model.user_features, model.item_features)
    rounded_last_ratings = [round(num, 1) for num in last_ratings[0][0]]

    movies = pd.read_csv("../data/movies.csv")
    movies["movie_ratings"] = rounded_last_ratings

    top_movies = top_rated_movies_by_emotion(movies, emotion, top_n=10)

    print("\n\nHere is the top 10 movies according to your mood:\n")

    recommendation = []
    for item in top_movies:
        print(item)
        recommendation.append(item)
    
    return elapsed_time, recommendation

def get_emotion():
    print("What is your current emotion? Type the related number:")
    print("1 - Happy")
    print("2 - Sad")
    print("3 - Angry")
    print("4 - Fear")
    print("5 - Surprised")

    while True:
        try:
            emotion = int(input("Enter the number corresponding to your emotion: "))
            if emotion in range(1, 6):
                return emotion
            else:
                print("Please enter a number between 1 and 5.")
        except ValueError:
            print("Please enter a valid number.")

if __name__ == "__main__":
    client_id = sys.argv[1]
    sssecred_id = sys.argv[2]

    emotion = get_emotion()

    print("--------"+client_id)

    try:
        client_id = int(client_id)
    except ValueError:
        print("Invalid client id is passed.")

    elapsed_time, results = start_client(client_id, emotion)
    integrateYggio(results,emotion,sssecred_id)
    #getYggioEmotion()

    print("\nElapsed time: {:.2f} seconds\n".format(elapsed_time))
