from gridworld import GridWorld

class Simulation:
    """
    Manages the simulation loop for the Hunter vs Prey reinforcement learning environment.
    """
    def __init__(self, hunter_brain, prey_brain):
        self.gw = GridWorld()
        self.hunter_brain = hunter_brain
        self.prey_brain = prey_brain
        self.h_score = 0
        self.p_score = 0


    def run_game(self, rend, instinct_test, steps = 500):
        """
        Runs a single game between the hunter and prey

        It handles the interaction loop between the agents
        and the environment. 
        
        :param rend: A boolean to indicate if rendering of this game 
                    is to take place
        :param instinct_test: A boolean to indicate whether learning 
                                will be enabled(False) or disabled(True)
        :param steps: The amount of clock ticks the game will have.
        """

        h_sensors, p_sensors = self.gw.reset()

        for i in range (steps):
            
            h_action = self.hunter_brain.predict(h_sensors)
            p_action = self.prey_brain.predict(p_sensors)
            new_h_sensors, new_p_sensors, h_reward, p_reward = self.gw.step(h_action, p_action)

            if (instinct_test == False):
            # this is where they will learn and update their weights ****NOTE NEED to create clone of brain so as to not override weights of parent
                self.hunter_brain.learn(h_sensors, h_action, h_reward, new_h_sensors)
                self.prey_brain.learn(p_sensors, p_action, p_reward, new_p_sensors)

            if rend == True:self.gw.render()

            h_sensors = new_h_sensors
            p_sensors = new_p_sensors

            self.h_score += h_reward
            self.p_score += p_reward

        return self.h_score, self.p_score
