# Movielens Data

The dataset, [Movielens100k](https://files.grouplens.org/datasets/movielens), has 100k movie ratings including client_id, movie_id, ratings, movie name and more.

## Download & Preprocess

The script will dowload and clean the Movielens dataset. In the end, you will get top 10 client ratings for 929 movies as pivot table. 

## Usage

```bash
./preprocess.sh https://files.grouplens.org/datasets/movielens/ml-100k.zip 
```