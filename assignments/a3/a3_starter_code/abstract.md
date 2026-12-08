# Abstract

**Measuring the Baldwin Effect**  
**Using a Genetic Algorithm & a Reinforcement Learning Model**

John Galang, Edwin Pang, Tarun Jaswal, and Diego Gonzalez Reyes

School of Computing Sciences and Mathematics, Mount Royal University

COMP 3625: Artificial Intelligence

Dr. Eric Chalmers

December 7, 2026

The Baldwin effect is tested by evolving linear function approximation Q-learning agents in a random 6x6 gridworld with walls, hazards, and a singular goal. Agents within the world can only sense four adjacent cells (up, down, left, right) when deciding which action to take. Each agent contains a 4 x 13 matrix where the rows are the list of directions, and the columns are 12 features of possible outcomes within the grid plus a bias value. After each action, only the weights in that direction's row are updated; i.e., if an agent moves right, only the ‘right’ row updates its feature weights. Each experiment runs for 100 generations, with 75 agents per generation, and each agent has a lifespan of 300 steps, where each step continuously updates different rows and accumulates a reward score where goal = +1, hazard = -1, and wall = 0 (with the grid re-randomizing every time an agent reaches the goal). By the end of a generation, the genetic algorithm evaluates the total reward for all 75 agents, selects the two highest scores (elitism) to pass their initial weights into the next generation, and fills the remaining 73 slots by picking parents using tournament selection, applying arithmetic crossover on starting weight matrices, and applying random mutations (size=0.15). 

To test the Baldwin effect, we run two experiments: ‘GA + learning’ and ‘GA alone’. In ‘GA + learning’, weights update at each step of the lifespan, whereas ‘GA alone’ relies on initial weights without updating each step across a lifespan. This runs across 30 matched random seeds, giving both groups the exact same initial populations and sequences of random grids. From observing the graphs within Figures 1, 2, and 3, we can see that there is evidence of the Baldwin effect for certain features. Overall, Q-learning gives higher fitness than evolution alone, and inherited weights gradually shift toward avoiding hazards and pursuing goals.


<p align="center">
    <img src="img/fig1_fitness.png" width = "50%"/>
</p>

**Fig 1.** Mean population fitness over 100 generations. GA + learning reaches positive reward (from -3.6 to +1.5), while GA alone plateaus in the negatives (from -18.3 to -4.0).     

<p align="center">
    <img src="img/fig2_tracked_weights.png" width = "50%"/>
</p>

**Fig 2.** Evolution of inherited starting weights of GA + Learning and GA alone for four features against the learned final weights from Generation 1. If the lines intersect and pass the gray line, future generations have successfully inherited what Generation 1 has learned. 

<p align="center">
    <img src="img/fig3_learned_vs_inherited.png" width = "50%"/>
</p>

**Fig 3.** Inherited starting weights vs end-of-life learned weights in GA + learning. Across four features, both lines shift in the adaptive direction while maintaining a persistent gap which is roughly constant for hazard features and widening for goal features. 

