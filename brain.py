import random
import copy

class Brain:
    def __init__(self, action_list, feature_list):
        """
        Holds the logic (Function Approximation) and the Genes (Weights).
        
        :param action_list: List of possible actions ex. ['up', 'down', 'left', 'right']
        :param feature_list: List of sensor names ex. ['wall_up', 'opp_north', etc...])
        """
        self.actions = action_list
        self.features = feature_list
        
        # Weights[action][feature] = value
        self.weights = {}
        
        for action in self.actions:
            self.weights[action] = {}
            self.weights[action]['bias'] = random.uniform(-1.0, 1.0) #gives each agent some diversity (has a base preferance for each action)
            
            # Initialize Weight for every feature
            for feature in self.features:
                self.weights[action][feature] = random.uniform(-1.0, 1.0) #that way they dont all behave the same

    def predict(self, sensor_dict):#Decides the best action based on sensor inputs
        """
        Decides the best action based on sensor inputs.

        Goes through each action the agent has and picks the one with the highest score
        
        :param sensor_dict: Dictionary of what the agent sees ex. {'wall_up': 1, etc..}
        :return: The name of the best action 
        """
        best_action = None
        max_score = -float('inf') #so if score is 0 and a weight is -10 then techncally its not better
        # but if it neg inf then it will be so it winnt run into the issue of being overlooked
        
        # Calculate Score for every possible action
        for action in self.actions:
            score = self._get_score(sensor_dict, action)
            
            if score > max_score: #checks if its best score so far
                max_score = score
                best_action = action
                
        return best_action


    def mutate(self, mutation_rate, mutation_strength):
        """
        Mutates the brain's weights by adding Gaussian noise.
        
        :param mutation_rate: Probability that a weight gets mutated
        :param mutation_strength: Standard deviation of Gaussian noise
        """
        import numpy as np
        
        for action in self.actions:
            # Mutate bias
            if random.random() < mutation_rate:
                self.weights[action]['bias'] += np.random.normal(0, mutation_strength)
            
            # Mutate feature weights
            for feature in self.features:
                if random.random() < mutation_rate:
                    self.weights[action][feature] += np.random.normal(0, mutation_strength)

    

    def crossover(self, partner):
        """
        Combines two brains into a baby brain

        Creates an entirely new brain then iterates over the genes
        replacing each gene with a 50% chance of either parent 
        
        :param partner: The brain getting crossed over aka the spouse

        :returns child: A child brain
        """
        child = Brain(self.actions, self.features) #initialize child brain(initially completely new brain)

#will replace the child weights with parents weights (making it an actual child of the parents)
        for action in self.actions: 
            if random.random() < 0.5:
                child.weights[action]['bias'] = self.weights[action]['bias']
            else:
                child.weights[action]['bias'] = partner.weights[action]['bias']
                
            for feature in self.features:
                if random.random() < 0.5:
                    child.weights[action][feature] = self.weights[action][feature]
                else:
                    child.weights[action][feature] = partner.weights[action][feature]
                    
        return child

    def clone(self):#if shoun wants to do something with elitism
        """
        Creates an exact clone

        Creates an exact clone which is important to see baldwin effect
        and not alter genes of parent before breeding.

        :returns new_brain: A clone of the original brain        
    
        """
        new_brain = Brain(self.actions, self.features)
        new_brain.weights = copy.deepcopy(self.weights) #need to use deepcopy or risk having refrences between objects copied instead of indepedant objects
        return new_brain
    

    def learn(self, sensors, action, reward, next_sensors, alpha=0.8, gamma=1):
        """
        Updates the weights using gradient descent
        

        :param sensors: The state before the action
        :param action: The action that was taken
        :param reward: The reward we got
        :param next_sensors: The state after the action
        :param alpha: The learning rate
        :param gamma: The discount factor for future rewards
        """
     
        next_action = self.predict(next_sensors) # See what we would do next
        
        next_val = self._get_score(next_sensors, next_action) #calculates the Q(s',a')
        
        target = reward + gamma * next_val
        
        current_val = self._get_score(sensors, action) # this is what we thought we would get
        
        error = target - current_val
        
        self.weights[action]['bias'] += alpha * error #update bias (gradient decsent)
        
        for feature, value in sensors.items(): #update the feature weights
            if value == 1: #if feature was active
                w = self.weights[action].get(feature, 0.0)
                self.weights[action][feature] = w + (alpha * error) 

    def _get_score(self, sensors, action):
        """
        Calculates the Q value for a specific action in a specific state

        :param sensors: The current state features
        :param action: The action to evaluate

        :returns score: A float of the calculated score
        """
       
        if action is None: return 0

        # Start with the Bias
        score = self.weights[action]['bias']
        
        # Add weights for active features
        for feature, value in sensors.items():
            if value != 0:
                score += self.weights[action].get(feature, 0.0) * value #gets the weight for the feature and just incase doesnt have one it will be 0
        return score
