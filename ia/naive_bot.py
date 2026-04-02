import sys
import os
from statistics import stdev
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'game'))

from game_engine import (FlappyBirdEnv)

def naive_action(state):
    bird_above_gap_top = state[3]
    if bird_above_gap_top < 0 or state[1] < -0.3:
        return 0

    return 1

def run(n_games=50):
    env = FlappyBirdEnv()
    scores = []

    for i in range(n_games):
        state = env.reset()
        done = False
        while not done:
            action = naive_action(state)
            state, reward, done = env.step(action)
        scores.append(env.score)
        print(f"Partie {i + 1} : score = {env.score}")

    print(f"\nScore moyen sur {n_games} parties : {sum(scores) / len(scores):.1f}")
    print(f"\nf1 score sur {n_games} parties:{stdev(scores)}, \nmax: {max(scores)} \nmin: {min(scores)}")


if __name__ == '__main__':
    run()