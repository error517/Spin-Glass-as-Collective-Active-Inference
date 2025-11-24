import numpy as np
from focal_agent import FocalAgent
from typing import List, Dict, Union, Literal

class CollectiveIntelligence:
    '''
    Manages a collection of FocalAgent instances, their network topology, and the simulation dynamics.     
    This class represents the higher-level spin glass system that emerges from the collective active inference of individual agents.    
    '''
    def __init__(self, grid_size: tuple[int, int], prior_precisions: Union[float, np.array], sensory_precisions: Union[float, Dict[int, Dict[int, float]]]):
        '''
        Initializes the spin glass system.         
        Args:             
            grid_size: A tuple (rows, cols) for the 2D lattice topology.             
            prior_precisions: The prior precision (ζ). Can be a single float for all agents
            or a numpy array of shape (rows, cols) for individual biases.
            sensory_precisions: The sensory precision (γ). Can be a single float for uniform interactions or a nested dictionary for agent-specific weights (e.g., {agent_id: {neighbor_id: precision}} for a Boltzmann machine).
        '''
        self.rows,self.cols = grid_size
        self.num_agents = self.rows * self.cols
        self.agents: List[FocalAgent] = []
        self.agent_map: Dict[int, FocalAgent] = {}
        self.history: List[np.array] = []

        self._create_agents(prior_precisions, sensory_precisions)
        self._build_2d_lattice_topology()

    def _create_agents(self, prior_precisions: Union[float, np.array], sensory_precisions: Union[float, Dict[int, Dict[int, float]]]):
        '''Helper method to instantiate all agents in the system.'''
        initial_spins = np.random.choice([-1, 1], size=self.num_agents)
        for i in range(self.num_agents):
            prior = prior_precisions if isinstance(prior_precisions, float) else prior_precisions.flatten()[i]

            # Handle agent-specific sensory precisions for Boltzmann machine equivalence
            if isinstance(sensory_precisions, dict): 
                sensory = sensory_precisions.get(i, {})
            else:
                sensory = sensory_precisions
            
            agent = FocalAgent(agent_id=i, initial_spin=initial_spins[i], prior_precision=prior, sensory_precisions=sensory)
            self.agents.append(agent)
            self.agent_map[i] = agent

    def _build_2d_lattice_topology(self):
        '''Helper method to connect agents in a 2D lattice with periodic boundary conditions (a torus).'''
        for r in range(self.rows):
            for c in range(self.cols):
                agent_id = r * self.cols + c
                agent = self.agent_map[agent_id]

                # Define neighbors with wrap-around logic
                neighbor_coords = [
                    ((r - 1) % self.rows, c),     # Top
                    ((r + 1) % self.rows, c),     # Bottom
                    (r, (c - 1) % self.cols),     # Left
                    (r, (c + 1) % self.cols)      # Right
                ]

                for nr, nc in neighbor_coords:
                    neighbor_id = nr * self.cols + nc
                    agent.neighbors.append(self.agent_map[neighbor_id])
    
    def get_system_state(self) -> np.array:
        '''Returns the current spin configuration of the system as a 2D numpy array.'''
        spins = np.array([agent.spin_state for agent in self.agents])
        return spins.reshape((self.rows, self.cols))
    
    def run_step_asynchronous(self):
        '''Runs a single step of the simulation using asynchronous updates (Glauber dynamics).'''

        # 1. Select one agent at random to update
        agent_to_update = np.random.choice(self.agents)

        # 2. The agent updates its belief based on the current state of its neighbors
        agent_to_update.update_belief()

        # 3. The agent selects its new spin state
        new_spin = agent_to_update.select_action()

        # 4. Update the agent's state in the system
        agent_to_update.spin_state = new_spin
    
    def run_step_synchronous(self):
        '''Runs a single step of the simulation using synchronous (parallel) updates.'''

        #1. First, calculate the next action for ALL agents without updating their states
        next_actions = {}
        for agent in self.agents:
            agent.update_belief()
            next_actions[agent.id] = agent.select_action()

        # 2. Then, update the state of ALL agents simultaneously
        for agent in self.agents:
            agent.spin_state = next_actions[agent.id]

    def run_simulation(self, num_steps: int, update_scheme: Literal['asynchronous', 'synchronous'] = 'asynchronous'):
        '''
        Executes the full simulation for a given number of steps.
        Args:
            num_steps: The total number of simulation steps to run.
            update_scheme: The update rule to use ('asynchronous' for Glauber dynamics or 'synchronous' for parallel updates).
        '''
        step_function = self.run_step_asynchronous if update_scheme == 'asynchronous' else self.run_step_synchronous

        self.history.append(self.get_system_state()) # Record initial state

        for _ in range(num_steps):
            step_function()
            self.history.append(self.get_system_state())
