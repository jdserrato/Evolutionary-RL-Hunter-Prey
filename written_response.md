# Jokes Laboratories Written Response



Jokes Laboratories Incorporated believes they are worthy of an A+ grade because although the Baldwin effect was not detected, among making use of proper object oriented programming practices, The GA was coded from scratch as well as the function approximation. We designed our objects to be modular so we could modify parts to test out different theories for our research. 
Function approximation was used because our Gridworld environment resembled a more realistic environment with multiagent interactions (hunter and a prey) as well as a dynamically changing 15x15 terrain.
Although dynamic, the environment is still generated in a way that provides the agents with an opportunity to learn instead of getting stuck.


## **Interesting Things Discovered**

* Saving the best performer each generation helps everyone improve faster. You can think of it like keeping the best athlete in the training group so others can learn from them.

* Over time, agents become better instinctively not just through practice. Like how humans today are born with stronger problem solving skills compared to ancestors.
	
* A very interesting experience was when the agents would actually find ways to benefit from behaviours we did not intend them to do. This forced us to continuously iterate our objects because at times it felt as though they were out smarting us…

    * For example: The prey figured out that since it can only be eaten when the hunter is on the same block, by constantly switching positions with the hunter it avoided getting eaten, while the hunter starved.
* In our bellman equation, by changing gamma to put more of an emphasis on the rewards of the future the hunter was better suited for travelling long distances to catch his meal. 

