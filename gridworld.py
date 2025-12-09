"""
Grid world class. Run this file for an interactive demo
"""

import numpy as np
import random
import matplotlib.pyplot as plt
from typing import Tuple

class GridWorld:

    def __init__(self, 
                 size=15, 
                 wall_probability=0.4, 
                 hazard_probability=0, 
                 state_includes_location=False, 
                 state_includes_sensory=True, 
                 randomize_each_trial=False,
                 ):
        """
        generates a grid world environment
        :param size: side length of the (square) gridworld
        :param wall_probability: probability of a cell being a wall
        :param hazard_probability: probability of a cell being a hazard
        :param state_includes_location: if True, the state dict contains the agent's x/y coordinates
        :param state_includes_sensory: if True, the state dict contains information about neighboring cells
        :param randomize_each_trial: if True, the gridworld is re-randomized each time .reset() is called, and when the agent reaches the goal.
        """
        if wall_probability + hazard_probability >= 1.0:
            raise ValueError('wall_fraction + hazard_fraction must be less than 1.0')
        
        if not state_includes_location and not state_includes_sensory:
            raise ValueError("must use at least one of state_includes_location and state_includes_sensory")

        self.wall_probability = wall_probability
        self.hazard_probability = hazard_probability
        self.randomize_each_trial = randomize_each_trial
        self.size = size
        self.feature_list = [
        "wall_up", "wall_down", "wall_left", "wall_right",
        "opponent_up", "opponent_down", "opponent_left", "opponent_right"
        ]

        self.colors = {
            'wall': (0.5, 0.5, 0.5),
        }

        self.state_includes_location=state_includes_location 
        self.state_includes_sensory=state_includes_sensory

        self.generate_maze()
        
        # Randomly chooses start states for hunter and prey
        x_h = random.randint(0, self.size - 1)
        y_h = random.randint(0, self.size - 1)
        x_p = random.randint(0, self.size - 1)
        y_p = random.randint(0, self.size - 1)
        
        while self.grid[x_h,y_h] != None:
            x_h = random.randint(0, self.size - 1)
            y_h = random.randint(0, self.size - 1)
        while self.grid[x_p,y_p] != None:
            x_p = random.randint(0, self.size - 1)
            y_p = random.randint(0, self.size - 1)

        # Create hunter and prey
        self.hunter = Player(start_state=(x_h,y_h))
        self.prey = Player(start_state=(x_p,y_p))

        self.h_backtrack_check = None
        self.p_backtrack_check = None

    def respawn(self):
        """
        Moves the hunter and prey to new random locations.
        Used after a capture to prevent 'reward farming'.
        """
        # Randomly choose new coordinates
        x_h = random.randint(0, self.size - 1)
        y_h = random.randint(0, self.size - 1)
        x_p = random.randint(0, self.size - 1)
        y_p = random.randint(0, self.size - 1)
        
        # Ensure not placing on a wall
        while self.grid[x_h,y_h] is not None:
            x_h = random.randint(0, self.size - 1)
            y_h = random.randint(0, self.size - 1)
        while self.grid[x_p,y_p] is not None:
            x_p = random.randint(0, self.size - 1)
            y_p = random.randint(0, self.size - 1)

        # Update agent positions
        self.hunter.current_coords = (x_h, y_h)
        self.prey.current_coords = (x_p, y_p)



    def generate_maze(self):
        """
        Generates a maze then randomly deletes walls
        """
        self.grid = np.full((self.size, self.size), 'wall', dtype=object)

        def carve(r, c):
            self.grid[r, c] = None
            dirs = [(2,0), (-2,0), (0,2), (0,-2)]
            random.shuffle(dirs)

            for dr, dc in dirs:
                nr, nc = r + dr, c + dc

                if 0 <= nr < self.size and 0 <= nc < self.size and self.grid[nr, nc] == 'wall':
                    self.grid[r + dr//2, c + dc//2] = None
                    carve(nr, nc)

        carve(0, 0)

        # Deletes random walls
        for row in range(self.size):
            for column in range(self.size):
                if random.random() > self.wall_probability:
                    self.grid[row, column] = None

    def reset(self) -> tuple:
        new_h_sensors, new_p_sensors, h_reward, p_reward = self.step('reset', 'reset')

        return new_h_sensors,new_p_sensors #initialize sim without needing to feed 1st actions

    def render(self):

        img = np.ones((self.size, self.size, 3))
        for i in range(self.size):
            for j in range(self.size):
                img[i, j] = self.colors.get(self.grid[i, j], (1.0, 1.0, 1.0))
        
        plt.cla()
        plt.imshow(img)
        plt.text(x=self.hunter.current_coords[1], y=self.hunter.current_coords[0], s='H', horizontalalignment='center', verticalalignment='center', size='xx-large')
        plt.text(x=self.prey.current_coords[1], y=self.prey.current_coords[0], s='P', horizontalalignment='center', verticalalignment='center', size='xx-large')
        plt.pause(0.01)
        


    def step(self, H_action: str, P_action: str) -> tuple[dict, float]:
            """
            Execute one step in the environment.
            Fixes 'Reward Farming' by punishing backtracking and balancing distance rewards.
            """
            
            # 1. Capture positions BEFORE movement to calculate distance/backtracking
            h_pos_before_move = self.hunter.current_coords
            p_pos_before_move = self.prey.current_coords
            
            prev_dist = abs(h_pos_before_move[0] - p_pos_before_move[0]) + \
                        abs(h_pos_before_move[1] - p_pos_before_move[1])

            # 2. Move agents
            if H_action != 'reset':
                self.hunter.move(self.grid, H_action)
                self.prey.move(self.grid, P_action)

            # 3. Check for CAPTURE
            if self.hunter.current_coords == self.prey.current_coords:
                H_reward = 10
                P_reward = -10
                self.respawn() 
                
                # Reset backtracking memory so they don't get punished for the teleport
                self.h_backtrack_check = None
                self.p_backtrack_check = None
            
            else:
                # Not a capture - Calculate Movement Rewards
                curr_dist = abs(self.hunter.current_coords[0] - self.prey.current_coords[0]) + \
                            abs(self.hunter.current_coords[1] - self.prey.current_coords[1])

                # --- FIX A: Balanced Rewards ---
                if curr_dist < prev_dist:
                    H_reward = 0.2
                    P_reward = -0.2
                elif curr_dist > prev_dist:
                    H_reward = -0.3 
                    P_reward = 0.3
                else:
                    H_reward = -0.1
                    P_reward = 0.1

                # --- FIX B: Anti-Oscillation (Backtracking Penalty) ---
                # If Hunter moved back to the exact tile it was at in the previous turn
                if self.hunter.current_coords == self.h_backtrack_check:
                    H_reward -= 0.5
                
                # If Prey moved back to previous tile
                if self.prey.current_coords == self.p_backtrack_check:
                    P_reward -= 0.5
                    
                # --- FIX C: Immobility Penalty (Hitting Walls) ---
                if self.hunter.current_coords == h_pos_before_move:
                    H_reward -= 0.5
                if self.prey.current_coords == p_pos_before_move:
                    P_reward -= 0.5

            # Update scores
            self.hunter.score += H_reward
            self.prey.score += P_reward

            # Update History for next turn (Store where we were BEFORE this move)
            self.h_backtrack_check = h_pos_before_move
            self.p_backtrack_check = p_pos_before_move
            
            return (self.hunter.get_current_state(self.grid, self.prey.current_coords),
                    self.prey.get_current_state(self.grid, self.hunter.current_coords),
                    H_reward, P_reward)

class Player:
    def __init__(self,
                 start_state,
                 state_includes_location=False, 
                 state_includes_sensory=True):
        
        self.current_coords = start_state
        self.score = 0
        self.state_includes_location=state_includes_location 
        self.state_includes_sensory=state_includes_sensory

        self.directions = {

            'up': np.array([-1, 0]), 
            'right': np.array([0, 1]), 
            'down': np.array([1, 0]), 
            'left': np.array([0, -1])
        }

    def get_actions(self, state=None):
        return list(self.directions)
    
    def move(self, grid, action):
        size = grid.shape[0]
        new_coords = self.current_coords + self.directions[action]
        if not(new_coords.min() < 0 or new_coords.max() >= size or grid[new_coords[0], new_coords[1]] == 'wall'):
            self.current_coords = tuple(new_coords)
    
    
    def get_current_state(self, grid, opponent_cords):
        size = grid.shape[0]
        state = {}
        if self.state_includes_location:
            state['x'] = int(self.current_coords[1])
            state['y'] = int(self.current_coords[0])

        if self.state_includes_sensory:
            for direction, state_delta in self.directions.items():
                test_pt = state_delta + self.current_coords
                # ... existing wall check code ...
                if test_pt.min() < 0 or test_pt.max() >= size or grid[test_pt[0], test_pt[1]] == 'wall':
                    state['wall_' + direction] = 1
                else:
                    state['wall_' + direction] = 0 # Explicitly set 0 if no wall

        # --- FIX: INVERTED SENSOR LOGIC ---
        dx = opponent_cords[1] - self.current_coords[1]
        dy = opponent_cords[0] - self.current_coords[0]
        
        # Use Proximity (1 - distance/max), so closer = higher value
        max_dist = size * 2
        
        # If dy is negative (opponent is up), strength is based on how CLOSE they are
        state['opponent_up'] = (1 - (abs(dy) / max_dist)) if dy < 0 else 0
        state['opponent_down'] = (1 - (abs(dy) / max_dist)) if dy > 0 else 0
        state['opponent_left'] = (1 - (abs(dx) / max_dist)) if dx < 0 else 0
        state['opponent_right'] = (1 - (abs(dx) / max_dist)) if dx > 0 else 0
        
        return state