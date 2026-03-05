import numpy as np

class Env:
    def __init__(self):
        # Defining the Shape of the Cliff Walking world from Sutton textbook( 4 rows and 2 columns)
        self.height = 4 
        self.width = 12 
        
        # Start position is bottom-left (S)9 X Y coordinates)
        self.posX = 0
        self.posY = 3
        
        # Goal position is bottom-right (G)( its the last cell in the grid at teh bottom row)
        self.endX = 11
        self.endY = 3
        
        self.actions = [0, 1, 2, 3]
        self.stateCount = self.height * self.width
        self.actionCount = len(self.actions)
        
        # Attribute to track if the agent fell over the cliff
        self.cliff = False 

    def reset(self):
        # Reset agent to start position for a new episode
        self.posX = 0
        self.posY = 3
        self.cliff = False
        state = self.width * self.posY + self.posX
        return state, 0, False

    def step(self, action):
        # Move the agent based on action 
        if action == 0 and self.posX > 0: self.posX -= 1   # Left
        elif action == 1 and self.posX < self.width - 1: self.posX += 1 # Right
        elif action == 2 and self.posY > 0: self.posY -= 1 # Up
        elif action == 3 and self.posY < self.height - 1: self.posY += 1 # Down

        # Check if the agent fell into the cliff region 
        # The cliff is Row 3, Columns 1 through 10
        if self.posY == 3 and 0 < self.posX < 11:
            self.cliff = True  # Agent is not safe and will get penalty 
            reward = -100      # Penalty  
            self.posX = 0      # Reset to start 
            self.posY = 3
        else:
            self.cliff = False # Agent is safe 
            reward = -1        # Normal step reward 

        done = self.posX == self.endX and self.posY == self.endY
        nextState = self.width * self.posY + self.posX
        return nextState, reward, done

    def randomAction(self):
        return np.random.choice(self.actions)

    def render(self):
        # Display the grid: O=Agent, T=Goal, X=Cliff 
        for i in range(self.height):
            for j in range(self.width):
                if self.posY == i and self.posX == j:
                    print("O", end='')
                elif i == 3 and 0 < j < 11:
                    print("X", end='') # X represents the cliff 
                elif self.endY == i and self.endX == j:
                    print("T", end='')
                else:
                    print(".", end='')
            print("")