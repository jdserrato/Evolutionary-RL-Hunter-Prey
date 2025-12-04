from gridworld import GridWorld

class Simulation:
    def __init__(self, hunter_brain, prey_brain):
        self.gw = GridWorld(stuff goes here)
        self.hunter_brain = hunter_brain
        self.prey_brain = prey_brain
        self.h_score = 0
        self.p_score = 0


    def run_game(self, steps = 100):
        """
        Runs a single game between a hunter and prey 
        
        :param steps: The number of moves/ticks the game session will have
        :return: The scores of the hunter and prey
        """

        h_sensors, p_sensors = self.gw.reset() 

        for i in range (steps):
            
            h_action = self.hunter_brain.predict(h_sensors)
            p_action = self.prey_brain.predict(p_sensors)
            new_h_sensors, new_p_sensors, h_reward, p_reward = self.gw.step(h_action, p_action)

            # this is where they will learn and update their weights ****NOTE NEED to create clone of brain so as to not override weights of parent
            self.hunter_brain.learn(h_sensors, h_action, h_reward, new_h_sensors)
            self.prey_brain.learn(p_sensors, p_action, p_reward, new_p_sensors)

            h_sensors = new_h_sensors
            p_sensors = new_p_sensors

            h_score += h_reward
            p_score += p_reward

        return self.h_score, self.p_score

