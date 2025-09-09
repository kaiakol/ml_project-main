import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pickle

def run(episodes, training=True, render=False):
    env = gym.make('FrozenLake-v1', map_name="8x8", is_slippery=True, render_mode='human' if render else None)
    if(training):
        q_table = np.zeros((env.observation_space.n, env.action_space.n))
    else:
        reader = open('TabQ/frozen_lake8x8.pkl', 'rb')
        q_table = pickle.load(reader)
        reader.close()

    learning_rate = 0.1 # learning rate. How much of the Q-values are updated after a new reward is received.
    discount_factor = 0.9 # discount factor. Prioritizing the importance of future rewards. 
    epsilon = 1 # epsilon greedy. From start, agent will choose random actions 100% of the time, then it will decrease to 0% over time.
    epsilon_decay_rate = 0.0001  # epsilon decay rate, how fast epsilon decreases. Gives 10000 episodes to reach 0.
    rng = np.random.default_rng() 
    reward_episode = np.zeros(episodes)
    
    #Training loop
    for i in range(episodes):
        state = env.reset()[0]  # 64 states
        terminated = False      # True if goal is reached or agent falls into a hole
        truncated = False       # True if actions are larger than the maximum number of steps (200)

        while(not terminated and not truncated):
            if training and rng.random() < epsilon:
                action = env.action_space.sample() #left, down, right, up
            else:
                #Choose the action with the highest Q-value for the current state
                action = np.argmax(q_table[state,:])

            #Action is taken in the environment
            new_state, reward, terminated, truncated, _ = env.step(action)

            #Bellman equation to update the Q-table 
            #Updates the Q-value for the current state-action pair based on the received reward and the maximum Q-value of the next state.
            # Q(s,a) = Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))
            if training:
                q_table[state,action] = q_table[state,action] + learning_rate * (
                    reward + discount_factor * np.max(q_table[new_state,:]) - q_table[state,action])

            state = new_state
        epsilon = max(epsilon - epsilon_decay_rate, 0)
        
        if(epsilon==0):
            learning_rate = 0.0001

        if reward == 1:
            reward_episode[i] = 1

    env.close()

    #Plotting the rewards
    total_reward = np.zeros(episodes)
    for j in range(episodes):
        total_reward[j] = np.sum(reward_episode[max(0, j-100):(j+1)])
    plt.plot(total_reward)
    plt.xlabel("Episode")
    plt.ylabel("Sum of rewards in last 100 episodes")
    plt.savefig('TabQ/frozen_lake8x8.png')

    #Print the Q-table if training is done
    if training:
        print("Final Q-table:")
        print(q_table)
        reader = open("TabQ/frozen_lake8x8.pkl","wb")
        pickle.dump(q_table, reader)
        reader.close()

if __name__ == '__main__':
    run(15000, training=True, render=False)
    # render=True for showing the virtual environment
    # training = False for testing the agent