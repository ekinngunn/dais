import pandas as pd

header = ["client_id", "movie_id", "rating", "timestamp"]
data = pd.read_csv("movielens/ml-100k/u.data", sep="\t", header=None)
data.columns = header

print("The unique number of clients is: ", len(data.client_id.unique()))
print("The unique number of movies is: ", len(data.movie_id.unique()))

# Filter movies which got total number of rating counts less than 20.
movie_counts = data['movie_id'].value_counts()
valid_movie_ids = movie_counts[movie_counts >= 20].index
movie_filtered_df = data[data['movie_id'].isin(valid_movie_ids)]

print("After movie filtering, the new total movie number is: ", len(movie_filtered_df.movie_id.unique()))

# Filter clients who has entered less than 20 ratings.
client_counts = movie_filtered_df['client_id'].value_counts()

# Filter the dataset to include only the rows with the top 10 client_id values
top_10_clients = client_counts
filtered_df = movie_filtered_df[movie_filtered_df['client_id'].isin(top_10_clients.index)]

print("Filtered client shape is: ", len(filtered_df.client_id.unique()))
print("Filtered movie shape is: ", len(filtered_df.movie_id.unique()))

filtered_df.drop(labels=["timestamp"], axis=1, inplace=True)

movie_df = pd.read_csv('movielens/ml-100k/u.item', sep="|",header=None, encoding="latin-1")
movie_df.drop(movie_df.columns[2:], axis=1, inplace=True)
movie_header = ["movie_id", "movie_name"]
movie_df.columns = movie_header

movie_df['movie_name'] = movie_df['movie_name'].str.replace(r'\s*\(\d+\)$', '', regex=True)

print(movie_df)

merged_df = pd.merge(filtered_df, movie_df[['movie_id', 'movie_name']], on='movie_id')
merged_df.sort_values(["client_id", "movie_id"], ascending=True, inplace=True)
merged_df.reset_index(inplace=True, drop=True)

column_order = ['client_id', 'movie_id', 'movie_name', 'rating']
merged_df = merged_df.reindex(columns=column_order)

rating_matrix = merged_df.pivot(index='client_id', columns='movie_id', values='rating').fillna(0)

csv_file = 'movielens_cleaned_pivot.csv'

rating_matrix.to_csv(csv_file, index=True)

def get_movie_names(movie_ids, dataframe):
    movie_names = []
    for movie_id in movie_ids:
        name = dataframe[dataframe['movie_id'] == movie_id]['movie_name'].values
        if len(name) > 0:
            movie_names.append(name[0])
        else:
            movie_names.append('Movie not found')
    return movie_names

movie_ids_list = rating_matrix.columns.to_list()

movie_names = get_movie_names(movie_ids_list, movie_df)

print(movie_names)