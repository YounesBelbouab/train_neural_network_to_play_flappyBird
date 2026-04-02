import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'game'))

from game_engine import FlappyBirdEnv

class Perceptron:
    def __init__(self, n_inputs=5):
        self.weights = np.random.uniform(-1, 1, n_inputs)
        self.bias = np.random.uniform(-1, 1)

    def forward(self, x):
        z = np.dot(self.weights, x) + self.bias
        # than : ramène la sortie entre -1 et 1
        return np.tanh(z)

    def decide(self, x):
        return 1 if self.forward(x) > 0 else 0


def run(n_games=100):
    env = FlappyBirdEnv()
    net = Perceptron()
    best_score = 0
    best_weight = None
    best_bias = None

    for _ in range(n_games):
        state = env.reset()
        done = False
        while not done:
            action = net.decide(state)
            state, reward, done = env.step(action)
        if best_score < env.score:
            best_score = env.score
            best_weight = net.weights.copy()
            best_bias = net.bias

        print(f"Meilleur score = {best_score}")
        print(f"Meilleur poids =  {best_weight}")
        print(f"Meilleur biais = {best_bias}")


if __name__ == '__main__':
    run()