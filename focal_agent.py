import numpy as np
from typing import List, Dict, Union

class FocalAgent:
    '''
    Represents a single agent (spin) in the collective active inference system. 
    This agent observes its neighbors, updates its internal belief about a hidden state based on those observations, and then selects an action (its own spin state)
    '''
    def __init__(self, agent_id: int, initial_spin: int, prior_precision: float, sensory_precisions: Union[float, Dict[int, float]]):
        self.id = agent_id
        self.spin_state = initial_spin
        self.neighbors: List['FocalAgent'] = []

        # Parameters of the agent's internal generative model
        self.prior_precision = prior_precision # ζ_i
        self.sensory_precisions = sensory_precisions # γ_i or γ_{ij}

        # The agent's posterior belief that the hidden state z is +1
        self.posterior_belief = 0.5 # Corresponds to ϕ_z


    def observe_neighbors(self) -> float:
        '''
        Observes the spin states of neighboring agents and calculates the weighted sum of their spins.
        Returns:
            float: The sum of observed spins, weighted by sensory precisions.
        '''
        weighted_spin_sum = 0.0
        if isinstance(self.sensory_precisions, dict):
            for neighbor in self.neighbors:
                precision = self.sensory_precisions.get(neighbor.id, 0.0)
                weighted_spin_sum += precision * neighbor.spin_state
        else:
            spin_sum = sum(neighbor.spin_state for neighbor in self.neighbors)
            weighted_spin_sum = self.sensory_precisions * spin_sum

        return weighted_spin_sum
    
    def update_belief(self):
        '''
        Updates the agent's posterior belief (ϕ_z) about the hidden state 'z' based on the observed spins of its neighbors.
        '''
        weighted_spin_sum = self.observe_neighbors()

        exponent = -2 * (self.prior_precision + weighted_spin_sum)
        self.posterior_belief = 1 / (1 + np.exp(exponent))

    def select_action(self) -> int:
        '''
        Selects a new spin state by sampling from the posterior belief over actions.
        Returns:
            int: The agent's new spin state, either +1 or -1.
        '''
        if np.random.rand() < self.posterior_belief:
            return 1
        else:
            return -1
        