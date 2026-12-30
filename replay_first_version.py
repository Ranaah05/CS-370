"""Repeat the first version's training with fixed seeds, to compare it with the second version.

The settings match Chow_Raner_ProjectTwo.ipynb: one game per epoch, and after every
move, 4 passes over 32 remembered moves in batches of 16. The game status is saved as text,
as it was then. Only the Keras calls are changed, to faster ones that do the same job.

Run: python replay_first_version.py 42 1 2
"""
import os, random, sys, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", message="Do not pass an")
import keras
import numpy as np
import tensorflow as tf
from keras.layers import Dense, PReLU
from keras.models import Sequential
from GameExperience import GameExperience
from TreasureMaze import TreasureMaze

MAX_GAMES = 1000
STEPS = {0: (0, -1), 1: (-1, 0), 2: (0, 1), 3: (1, 0)}   # left, up, right, down

maze = np.array([
    [1., 0., 1., 1., 1., 1., 1., 1.],
    [1., 0., 1., 1., 1., 0., 1., 1.],
    [1., 1., 1., 1., 0., 1., 0., 1.],
    [1., 1., 1., 0., 1., 1., 1., 1.],
    [1., 1., 0., 1., 1., 1., 1., 1.],
    [1., 1., 1., 0., 1., 0., 0., 0.],
    [1., 1., 1., 0., 1., 1., 1., 1.],
    [1., 1., 1., 1., 0., 1., 1., 1.]
])


def build_model():
    model = Sequential()
    model.add(Dense(maze.size, input_shape=(maze.size,)))
    model.add(PReLU())
    model.add(Dense(maze.size))
    model.add(PReLU())
    model.add(Dense(4))
    model.compile(optimizer='adam', loss='mse')
    return model


@tf.function(reduce_retracing=True)
def run_model(model, envstates):
    return model(envstates, training=False)


def predict_q(model, envstates):
    return run_model(model, tf.constant(envstates, dtype=tf.float32)).numpy()


# Same targets as GameExperience.get_data, worked out for the whole batch at once
class FastExperience(GameExperience):
    def get_data(self, data_size=10):
        chosen = np.random.choice(len(self.memory), data_size, replace=False)
        batch = [self.memory[j] for j in chosen]
        inputs = np.vstack([episode[0] for episode in batch])
        targets = predict_q(self.model, inputs)
        best_next = predict_q(self.model, np.vstack([episode[3] for episode in batch])).max(axis=1)
        for i, (_, action, reward, _, game_over) in enumerate(batch):
            targets[i, action] = reward if game_over else reward + self.discount * best_next[i]
        return inputs, targets


# Fewest moves from each square to the treasure (breadth-first search)
def bfs_distances(qmaze):
    distances, queue = {qmaze.target: 0}, [qmaze.target]
    while queue:
        cell = queue.pop(0)
        for action in qmaze.valid_actions(cell):
            next_cell = (cell[0] + STEPS[action][0], cell[1] + STEPS[action][1])
            if next_cell not in distances:
                distances[next_cell] = distances[cell] + 1
                queue.append(next_cell)
    return distances


# Play from every free square with no random moves. Returns moves to win, or None for a loss.
def test_all_squares(model, qmaze):
    results = {}
    for cell in qmaze.free_cells:
        qmaze.reset(cell)
        moves, status = 0, 'not_over'
        while status == 'not_over':
            action = np.argmax(predict_q(model, qmaze.observe())[0])
            _, _, status = qmaze.act(action)
            moves += 1
        results[cell] = moves if status == 'win' else None
    return results


def train(seed):
    keras.utils.set_random_seed(seed)
    model = build_model()
    qmaze = TreasureMaze(maze)
    experience = FastExperience(model, max_memory=512)
    epsilon = 0.1
    win_history = []

    for game in range(1, MAX_GAMES + 1):
        qmaze.reset(random.choice(qmaze.free_cells))
        envstate, status = qmaze.observe(), 'not_over'
        while status == 'not_over':
            previous = envstate
            if np.random.rand() < epsilon:
                action = random.choice(qmaze.valid_actions())
            else:
                action = np.argmax(predict_q(model, previous)[0])
            envstate, reward, status = qmaze.act(action)
            experience.remember([previous, action, reward, envstate, status])
            if len(experience.memory) >= 32:
                inputs, targets = experience.get_data(32)
                for _ in range(4):
                    order = np.random.permutation(32)
                    for part in (order[:16], order[16:]):
                        model.train_on_batch(inputs[part], targets[part])
        win_history.append(status == 'win')

        recent = win_history[-32:]
        if sum(recent) / len(recent) > 0.9:
            epsilon = 0.05
        if sum(recent) == 32 and all(test_all_squares(model, qmaze).values()):
            break
    return game, test_all_squares(model, qmaze), bfs_distances(qmaze)


for seed in [int(s) for s in sys.argv[1:]] or [42, 1, 2]:
    games, results, shortest = train(seed)
    wins = sum(moves is not None for moves in results.values())
    same = sum(moves == shortest[cell] for cell, moves in results.items())
    print("seed %d: %d games, wins %d of %d, shortest paths %d of %d"
          % (seed, games, wins, len(results), same, len(results)), flush=True)
