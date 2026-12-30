# Treasure hunt

Can a pirate learn its way through a maze from rewards alone? For my CS 370 project, I trained a deep Q-learning agent to reach the treasure in an 8x8 maze. I later came back to it with more machine learning experience, to test it properly and see whether I could improve it.

## What I found

- **The first version already worked.** It learned to win from all 50 starting squares in 138 games.
- **The second version didn't beat it on games.** It needed 700 to 1,300, so it learns from each game less efficiently.
- **The second version finds better paths.** Over three seeds, it took a shortest path from 146 of 150 starts, against 96 of 150 for the first version's method.
- **Winning isn't the same as finding the shortest path.** Both versions stop training once the pirate wins from everywhere, and neither checks path length.

![The second version's path from the top-left corner to the treasure, in 24 moves](learned_path.png)

*The second version's path (seed 42): 24 moves, the fewest possible.*

## Model comparison

Each trained pirate played one game from each of the 50 free squares, with no random moves. Breadth-first search (BFS), which reads the map, gave the shortest possible paths.

| Seed | First version: games | Wins | Shortest paths | Second version: games | Wins | Shortest paths |
|---|---|---|---|---|---|---|
| 42 | 151 | 50 of 50 | 38 of 50 | 1,000 | 50 of 50 | 50 of 50 |
| 1 | 113 | 50 of 50 | 44 of 50 | 700 | 50 of 50 | 46 of 50 |
| 2 | 447 | 50 of 50 | 14 of 50 | 1,300 | 50 of 50 | 50 of 50 |

The first version didn't set a seed, so its 138-game run can't be repeated exactly. The table repeats its training method with fixed seeds, using `replay_first_version.py`.

## How it works

The network looks at the maze and scores four moves: left, up, right and down. Reaching the treasure earns 1, a new square costs 0.04, and a visited square or a wall costs 0.25. The pirate takes the best-scoring move, apart from 5 to 10% random moves while training.

| | First version | Second version |
|---|---|---|
| Training after each move | 4 passes over 32 past moves | 1 pass over 128 past moves |
| Games per epoch | 1 | 100 |
| Learns from later rewards | No, because of a bug | Yes |
| Fixed seed | No | Yes |

**The bug:** the game status was saved as text, and Python treats the text `'not_over'` as true. Every move looked like the end of a game, so the pirate learned only from each move's immediate cost. The first version still won, but the second version fixes this.

The second version also replaces slow `model.predict` calls. Seed 42 trained in 1.9 minutes on an Apple M2 laptop.

## Limits

- This is one small maze and three seeds. The pirate was tested on the maze it trained on, so it hasn't learned mazes in general.
- I chose the second version's settings using seed 42.
- Several things changed between versions, so I can't say which one improved the paths.
- For a known maze this small, BFS is simpler and needs no training.

## Run it

The code needs two class files that aren't in this repo, `TreasureMaze.py` and `GameExperience.py`. Put them next to the notebook. Then, with Python 3.10:

```bash
pip install -r requirements.txt
jupyter notebook Chow_Raner_ProjectTwo_Fixed.ipynb
python replay_first_version.py 42 1 2
```

The notebook takes about 6 minutes, and the script takes several more. You can also read the notebooks without running them, because the results are saved in them.

## Files

- `Chow_Raner_ProjectTwo.ipynb`: the first working version. It needs an older version of Keras to run.
- `Chow_Raner_ProjectTwo_Fixed.ipynb`: the second version, with all its results.
- `replay_first_version.py`: repeats the first version's training with fixed seeds.

## Credits

The class provided `TreasureMaze.py`, `GameExperience.py`, the maze, the network, the drawing and game-playing functions, and the pseudocode for the training loop, `qtrain`. My part of the assignment was completing `qtrain`.
