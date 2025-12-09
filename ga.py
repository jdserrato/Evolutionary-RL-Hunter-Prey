import numpy as np
import random
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import time

from gridworld import GridWorld
from simulation import Simulation
from brain import Brain

# --- Hyperparameters ---
POPULATION_SIZE = 20
GA_GENERATIONS = 150
NUM_PARENTS = 50
MUTATION_RATE = 0.1  # Probability of a weight being mutated
MUTATION_STRENGTH = 0.5 # Strength of Gaussian noise added during mutation


# --- Main Simulation Loop ---

'''
Purpose - 
Runs GA where hunter and prey agents evolve over multiple generations
It evaluates their performance, selects the best perfermers, breeds new agents through crossover and mutation, 
and returns the best evolved brains

Parameters -
gw: The environment containing the hunter and prey setup, action, sets, and features.

Returns - 
Tuple: (best_hunter_brain, best_prey_brain) -> the top performing hunter and prey agents from the final generation.

'''
def run_genetic_simulation(gw: 'GridWorld'):
    """
    Runs 150 generations of genetic algorithm on Hunter and Prey populations.
    
    Each generation:
    1. Evaluates all individuals via simulation (run_game)
    2. Selects top 50% as parents based on fitness
    3. Creates new generation via crossover + mutation
    4. Keeps the best individual (elitism)
    """
    
    print(f"--- Starting GA Simulation (Pop={POPULATION_SIZE}, Gens={GA_GENERATIONS}) ---")
    
    # Initialize first generation with random brains
    hunter_population = [Brain(gw.hunter.get_actions(), gw.feature_list) for _ in range(POPULATION_SIZE)]
    prey_population = [Brain(gw.prey.get_actions(), gw.feature_list) for _ in range(POPULATION_SIZE)]
    
    # Track instinct (initial performance before learning) for Baldwin Effect visualization
    hunter_instinct_history = []
    prey_instinct_history = []

    render = False
    
    # --- MAIN EVOLUTION LOOP ---
    for gen in range(GA_GENERATIONS):

        if gen % 10 == 0:
            render = True

        hunter_instinct_scores = []
        prey_instinct_scores = []
        hunter_lifetime_scores = []
        prey_lifetime_scores = []
        
        # --- EVALUATE: Run each brain pair through simulation ---
        for i in range(POPULATION_SIZE):

            # Test INSTINCT: Measure performance with NO learning (first 20 steps)
            sim_instinct = Simulation(hunter_population[i].clone(), prey_population[i].clone())
            h_instinct, p_instinct = sim_instinct.run_game(rend=False, instinct_test=True, steps=20)
            hunter_instinct_scores.append(h_instinct)
            prey_instinct_scores.append(p_instinct)
            
            # Test LIFETIME: Full training with learning enabled (100 steps)
            sim_lifetime = Simulation(hunter_population[i].clone(), prey_population[i].clone())
            h_lifetime, p_lifetime = sim_lifetime.run_game(rend=render, instinct_test=False, steps=200)
            hunter_lifetime_scores.append(h_lifetime)
            prey_lifetime_scores.append(p_lifetime)

            if render == True:
                render = False
        
        # Track instinct performance for Baldwin Effect analysis
        hunter_instinct_history.append(np.mean(hunter_instinct_scores))
        prey_instinct_history.append(np.mean(prey_instinct_scores))
        
        print(f"Gen {gen + 1}/{GA_GENERATIONS} | Hunter Instinct Avg: {np.mean(hunter_instinct_scores):.2f} | Prey Instinct Avg: {np.mean(prey_instinct_scores):.2f}")
        print(f"                    | Hunter Lifetime Avg: {np.mean(hunter_lifetime_scores):.2f} | Prey Lifetime Avg: {np.mean(prey_lifetime_scores):.2f}")
        
        # --- SELECT: Sort by lifetime fitness (agents that learn better) and take top 50% as parents ---
        h_indices = sorted(range(len(hunter_lifetime_scores)), key=lambda i: hunter_lifetime_scores[i], reverse=True)
        p_indices = sorted(range(len(prey_lifetime_scores)), key=lambda i: prey_lifetime_scores[i], reverse=True)
        
        h_sorted = [(hunter_population[i], hunter_lifetime_scores[i]) for i in h_indices]
        p_sorted = [(prey_population[i], prey_lifetime_scores[i]) for i in p_indices]
        
        hunter_parents = [brain for brain, score in h_sorted[:NUM_PARENTS]]
        prey_parents = [brain for brain, score in p_sorted[:NUM_PARENTS]]
        
        # --- REPRODUCE: Create next generation ---
        new_hunter_pop = [h_sorted[0][0].clone()]  # Elitism: keep the best
        new_prey_pop = [p_sorted[0][0].clone()]
        
        # Fill the rest of the new population via crossover and mutation
        while len(new_hunter_pop) < POPULATION_SIZE:
            # Randomly select two parents
            p1_h, p2_h = random.sample(hunter_parents, 2)
            p1_p, p2_p = random.sample(prey_parents, 2)
            
            # Crossover
            child_h = p1_h.crossover(p2_h)
            child_p = p1_p.crossover(p2_p)
            
            # Mutation
            child_h.mutate(MUTATION_RATE, MUTATION_STRENGTH)
            child_p.mutate(MUTATION_RATE, MUTATION_STRENGTH)
            
            new_hunter_pop.append(child_h)
            if len(new_hunter_pop) < POPULATION_SIZE:
                # Create a second child and repeat for prey
                child_h2 = p1_h.crossover(p2_h)
                child_h2.mutate(MUTATION_RATE, MUTATION_STRENGTH)
                new_hunter_pop.append(child_h2)
            
            new_prey_pop.append(child_p)
            if len(new_prey_pop) < POPULATION_SIZE:
                child_p2 = p1_p.crossover(p2_p)
                child_p2.mutate(MUTATION_RATE, MUTATION_STRENGTH)
                new_prey_pop.append(child_p2)
        
        # Trim to exact population size (in case we added one too many)
        hunter_population = new_hunter_pop[:POPULATION_SIZE]
        prey_population = new_prey_pop[:POPULATION_SIZE]

        # Print completion for this generation with best fitnesses
        best_h_fit = h_sorted[0][1]
        best_p_fit = p_sorted[0][1]
        print(f"Generation {gen + 1} completed. New populations created. Best Hunter fit: {best_h_fit:.2f}, Best Prey fit: {best_p_fit:.2f}")
    
    # --- ANALYSIS: Plot Baldwin Effect ---
    print("\nGA Evolution Complete. Generating Baldwin Effect Plot.")
    plot_baldwin_effect(hunter_instinct_history, prey_instinct_history)
    
    # Return the best evolved individuals from the final generation
    return hunter_population[0], prey_population[0]

'''
Purpose - 
Creates a line graph showing how instinctual performance(initial skill before learning changes over generations- showing the Baldwin effect)

Parameters -
hunter_history: Average instinct performance of hunters across generations.
prey_history: Average instinct performance of prey across generations.

Returns - 
only displays plot

'''
def plot_baldwin_effect(hunter_history: List[float], prey_history: List[float]):
    """Plots the initial performance over generations to visualize the Baldwin Effect."""
    
    plt.figure(figsize=(12, 6))
    generations = range(1, len(hunter_history) + 1)
    
    plt.plot(generations, hunter_history, label='Hunter Initial Performance (Instinct)', color='orangered', linewidth=3)
    plt.plot(generations, prey_history, label='Prey Initial Performance (Instinct)', color='blue', linewidth=3)
    
    if hunter_history:
        # Show the baseline performance of the first generation's random instincts
        plt.axhline(y=hunter_history[0], color='r', linestyle='--', alpha=0.5, label='Gen 1 Baseline')
    
    plt.title('Baldwin Effect: Instinctual Policy Improvement Over Generations')
    plt.xlabel('Generation')
    plt.ylabel('Average Initial Cumulative Reward (First 20 Steps)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()

# --- Main Execution ---
def main():
    gw = GridWorld()
    start_time = time.time()
    best_hunter, best_prey = run_genetic_simulation(gw)
    total_seconds = time.time() - start_time
    pretty = time.strftime('%H:%M:%S', time.gmtime(total_seconds))
    print(f"\nFinal Best Evolved Hunter and Prey are ready.")
    print(f"Total elapsed time: {total_seconds:.2f} seconds ({pretty})")

main()
