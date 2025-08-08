import pandas as pd

df = pd.read_csv("movielens_cleaned_pivot.csv", index_col="client_id")

# Calculate the total number of elements in the DataFrame
total_elements = df.size

# Calculate the number of zero elements in the DataFrame
zero_elements = (df == 0).sum().sum()

# Calculate the sparsity rate
sparsity_rate = zero_elements / total_elements

print("Sparsity rate:", sparsity_rate)