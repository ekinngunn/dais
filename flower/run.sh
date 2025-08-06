#!/bin/bash

CLIENT1="$1"
CLIENT2="$2"
CLIENT_S="$3"

pip install -r requirements.txt

cd ../data

./preprocess.sh https://files.grouplens.org/datasets/movielens/ml-100k.zip 

cd ../flower

# Create a new tmux session named 'my_session'
tmux new-session -d -s my_session

# Split the window vertically into three panes
tmux split-window -v -t my_session

# Select the first pane and set the header
echo "Starting server"
tmux select-pane -t my_session:0.0
tmux send-keys -t my_session:0.0 'printf "\033]2;Server\033\\"' Enter

# Run server.py in the first pane
tmux send-keys -t my_session:0.0 "python server.py $CLIENT_S" Enter

# Wait for the server to start
sleep 2

# Split the second pane horizontally
tmux split-window -h -t my_session

# Select the second pane and set the header
tmux select-pane -t my_session:0.1
tmux send-keys -t my_session:0.1 'printf "\033]2;Client 1\033\\"' Enter

# Run client.py in the second pane
tmux send-keys -t my_session:0.1 "python client.py $CLIENT1" Enter

# Split the third pane horizontally
tmux split-window -h -t my_session

# Select the third pane and set the header
tmux select-pane -t my_session:0.2
tmux send-keys -t my_session:0.2 'printf "\033]2;Client 2\033\\"' Enter

# Run client2.py in the third pane
tmux send-keys -t my_session:0.2 "python client.py $CLIENT2" Enter

# Attach to the tmux session to view the panes
tmux attach-session -t my_session

# Enable CTRL+C to stop all background processes
trap "trap - SIGTERM && kill -- -$$" SIGINT SIGTERM
# Wait for all background processes to complete
wait
