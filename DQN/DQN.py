import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random
import torch
from torch import nn
import torch.nn.functional as F
import pickle

# Define DQN Model, feedforward neural network
class DQN(nn.Module):
    def __init__(self, in_states, hidden_size, out_actions): # 64 input states, 64 hl nodes, 4 output actions
        super().__init__()

        # Network layers
        self.fc1 = nn.Linear(in_states, hidden_size) # first fully connected layer
        self.out = nn.Linear(hidden_size, out_actions) # output

    def forward(self, x):
        x = F.relu(self.fc1(x)) # ReLu activation
        x = self.out(x) # Output calculated
        return x
        
# Class for replay memory
class ReplayMemory():
    def __init__(self, maxlen):
        self.memory = deque([], maxlen=maxlen)

    def append(self, transition):
        self.memory.append(transition)
            
    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)
            
    def __len__(self):
        return len(self.memory)
            
# FrozenLake DQL
class FrozenLakeDQL():
    # Define hyperparameters
    learning_rate = 0.001 #How much you adjust network weights
    discount_factor = 0.9
    network_sync_rate = 10 # Number of steps agent takes before syncing the policy and target network
    replay_memory_size = 1000 # Size of replay memory
    mini_batch_size = 32 # Size of training data sampled from replay memory

    # Neural network
    # NN Loss function using Mean Squared Error, used to minimize difference between current q-value in policy network, and target q-value calculated from Bellman equation.
    # Used in optimization
    loss_fn = nn.MSELoss() 
    optimizer = None # NN Optimizer

    ACTIONS = ['L', 'D', 'R', 'U'] # L(eft), D(own), R(ight), U(p)

    # Train FrozenLake environment
    def train(self, episodes, render=False, is_slippery=True):
        # FrozenLake instance
        env = gym.make('FrozenLake-v1', map_name = "8x8", is_slippery=is_slippery, render_mode='human' if render else None)
        num_states = env.observation_space.n # 64
        num_actions = env.action_space.n # 4

        epsilon = 1 # 100% random actions
        memory = ReplayMemory(self.replay_memory_size) # Size 1000

        # Create policy and target network
        policy_dqn = DQN(in_states=num_states, hidden_size=num_states, out_actions=num_actions)
        target_dqn = DQN(in_states=num_states, hidden_size=num_states, out_actions=num_actions)

        # Make the target and policy network weights equal
        target_dqn.load_state_dict(policy_dqn.state_dict())

        # Policy network optimizer using "Adam"
        self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self)
                
        # Keeps track of rewards collected per episode. Initialized to 0's
        rewards_per_ep = np.zeros(episodes)

        # For graphing:
        epsilon_history = []

        # Track number of steps. Used to determine when to sync policy and target network.
        step_count = 0

        # Main training loop
        for i in range(episodes):
            state = env.reset()[0] # Initialized to state 0
            terminated = False # True when agent falls in hole or reached goal
            truncated = False # True when agent takes more than 200 actions

            # Agent navigates map until it falls into hole or reaches goal
            while(not terminated and not truncated):

                # Select action based on epsilon-greedy algorithm
                if random.random() < epsilon:
                    action = env.action_space.sample() 
                else:
                    # Select best action
                    with torch.no_grad():
                        action = policy_dqn(self.state_to_dqn_input(state, num_states)).argmax().item()

                # Execute action
                next_state, reward, terminated, truncated, _ = env.step(action)

                memory.append((state, action, next_state, reward, terminated))

                state = next_state

                step_count += 1
                    
            if reward == 1:
                rewards_per_ep[i] = 1

            # Optimize if ready and if at least 1 reward has been collected
            if len(memory) > self.mini_batch_size and np.sum(rewards_per_ep) > 0:
                mini_batch = memory.sample(self.mini_batch_size) # Batch of training data from memory
                self.optimize(mini_batch, policy_dqn, target_dqn)

                # Decay epsilon
                epsilon_decay_rate = 0.0001
                epsilon = max(epsilon - epsilon_decay_rate, 0)

                if epsilon == 0:
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = 0.0001  # reduce learning rate after full exploitation
                epsilon_history.append(epsilon)

                # Copy policy network to target network after a certain number of steps
                if step_count > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    step_count = 0
        
        # Close environment
        env.close()

        # Save policy
        with open("DQN/frozen_lake_dqn.pkl", "wb") as f:
            pickle.dump(policy_dqn.state_dict(), f)

        # --- Subplot 1: Training Reward ---
        plt.figure(1)
        sum_rewards = np.zeros(episodes)
        for x in range(episodes):
            sum_rewards[x] = np.sum(rewards_per_ep[max(0, x-100):(x+1)])
        plt.subplot(121)
        plt.xlabel("Episode")
        plt.ylabel("Reward Sum (Last 100)")    
        plt.plot(sum_rewards, label="Sum of rewards")
        plt.title("Training Performance")

        # --- Subplot 2: Epsilon Decay ---
        plt.subplot(122)
        plt.plot(epsilon_history, label="Epsilon")
        plt.title("Epsilon Decay During Training")

        plt.savefig('DQN/frozen_lake_dqn.png') 

    # Optimize policy network
    def optimize(self, mini_batch, policy_dqn, target_dqn):

        num_states = policy_dqn.fc1.in_features # 64

        current_q_list = [] # Outputs (Q values) for policy network
        target_q_list = [] # Outputs (Q values) for target network

        # Replaying the experience
        for state, action, next_state, reward, terminated in mini_batch:
            if terminated:
                # Target Q value = reward
                target = torch.FloatTensor([reward])
            else:
                # Calculate target Q value
                with torch.no_grad():
                    target = torch.FloatTensor(
                    reward + self * target_dqn(self.state_to_dqn_input(next_state, num_states)).max()
                    )
            # Passing states into policy network to get current Q values
            current_q = policy_dqn(self.state_to_dqn_input(state, num_states))
            current_q_list.append(current_q)

            # Passing same thing to target network
            target_q = target_dqn(self.state_to_dqn_input(state, num_states))

            # Adjust the specific action to the new target that was just calculated
            target_q[action] = target
            target_q_list.append(target_q)

        # Compute loss for whole minibatch
        loss = self.loss_fn(torch.stack(current_q_list), torch.stack(target_q_list))

        # Optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    # Encode state
    def state_to_dqn_input(self, state:int, num_states:int)-> torch.Tensor:
        input_tensor = torch.zeros(num_states)
        input_tensor[state] = 1
        return input_tensor

    # Runs FrozenLake environment with the learned policy
    def test(self, episodes, is_slippery=True):
        # FroxzenLake instance
        env = gym.make('FrozenLake-v1', map_name = "8x8", is_slippery=is_slippery, render_mode='human')
        num_states = env.observation_space.n
        num_actions = env.action_space.n

        # Load learned policy
        policy_dqn = DQN(in_states=num_states, hidden_size=num_states, out_actions=num_actions)
        with open("DQN/frozen_lake_dqn.pkl", "rb") as f:
            state_dict = pickle.load(f)
            policy_dqn.load_state_dict(state_dict)
        policy_dqn.eval()

        for i in range(episodes):
            state = env.reset()[0] # Initialize to state 0
            terminated = False # True when agent falls in hole or reaches goal
            truncated = False # True when agent takes more than 200 actions

            # Agent navigates map until it falls into hole, reaches goal, or takes more than 200 actions
            while(not terminated and not truncated):

                # Select best action
                with torch.no_grad():
                    action = policy_dqn(self.state_to_dqn_input(state, num_states)).argmax().item()

                # Select action
                state, reward,terminated,truncated,_ = env.step(action)

        env.close()
     
    # Print DQN
    def print_dqn(self, dqn):
        num_states = dqn.fc1.in_features

        for s in range(num_states):
            q_values = ''
            best_action = self.ACTIONS[dqn(self.state_to_dqn_input(s, num_states)).argmax()]

            print(f'{s:02}, {best_action}, [{q_values}]', end = ' ')
            if (s+1)%4 == 0:
                print()

            
if __name__ == '__main__':
    frozen_lake = FrozenLakeDQL()
    is_slippery = True
    frozen_lake.train(15000, is_slippery=is_slippery)
    frozen_lake.test(4, is_slippery=is_slippery)





            
