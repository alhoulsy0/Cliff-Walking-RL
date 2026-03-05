# This is the original environment required for the submission zip 
import numpy as np

class Env:
    def __init__(self):
        self.height = 5
        self.width = 5
        self.posX = 0
        self.posY = 0
        self.endX = 4
        self.endY = 4
        self.actions = [0, 1, 2, 3]
        self.stateCount = self.height * self.width
        self.actionCount = len(self.actions)

    def reset(self):
        self.posX = 0
        self.posY = 0
        return 0, 0, False

    def step(self, action):
        if action == 0 and self.posX > 0: self.posX -= 1
        elif action == 1 and self.posX < self.width - 1: self.posX += 1
        elif action == 2 and self.posY > 0: self.posY -= 1
        elif action == 3 and self.posY < self.height - 1: self.posY += 1

        reward = 1 if (self.posX == self.endX and self.posY == self.endY) else 0
        done = self.posX == self.endX and self.posY == self.endY
        state = self.width * self.posY + self.posX
        return state, reward, done

    def render(self):
        for i in range(self.height):
            for j in range(self.width):
                if self.posY == i and self.posX == j: print("O", end='')
                elif self.endY == i and self.endX == j: print("T", end='')
                else: print(".", end='')
            print("")

    def randomAction(self):
        return np.random.choice(self.actions)