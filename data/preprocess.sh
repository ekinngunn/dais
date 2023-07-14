#!/bin/bash

URL="$1"

mkdir -p movielens

curl -o movielens/ml-100k.zip ${URL}

unzip -d movielens movielens/ml-100k.zip

rm movielens/ml-100k.zip

python preprocess_movielens.py