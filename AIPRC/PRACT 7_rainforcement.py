import numpy as np
import random
import matplotlib.pyplot as plt

# Define the environment size (grid dimensions)
grid_size = (5, 5)  # 5x5 grid
goal_state = (4, 4)  # goal is at the bottom-right corner
start_state = (0, 0)  # start at the top-left corner

# Define the actions
actions = ['up', 'down', 'left', 'right']
action_map = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}

# Q-learning parameters
learning_rate = 0.1    # Alpha
discount_factor = 0.9  # Gamma
epsilon = 0.1         # Epsilon for epsilon-greedy policy
num_episodes = 1000   # Number of episodes for training
max_steps_per_episode = 100  # Maximum steps per episode

# Initialize Q-table (state-action value table)
q_table = np.zeros((grid_size[0], grid_size[1], len(actions)))

# Reward function: -1 for each step, +100 for reaching the goal
def reward_function(state):
    if state == goal_state:
        return 100  # reward for reaching the goal
    return -1  # penalty for each step

# Choose action based on epsilon-greedy policy
def choose_action(state):
    if random.uniform(0, 1) < epsilon:
        # Exploration: random action
        return random.choice(actions)
    else:
        # Exploitation: choose the best action based on Q-table
        state_x, state_y = state
        q_values = q_table[state_x, state_y, :]
        max_q_value = np.max(q_values)
        max_actions = [actions[i] for i in range(len(actions)) if q_values[i] == max_q_value]
        return random.choice(max_actions)

# Take action and get the next state
def take_action(state, action):
    state_x, state_y = state
    move = action_map[action]
    new_x = max(0, min(grid_size[0] - 1, state_x + move[0]))  # Ensure we don't go out of bounds
    new_y = max(0, min(grid_size[1] - 1, state_y + move[1]))  # Ensure we don't go out of bounds
    return (new_x, new_y)

# Q-learning algorithm
def train_q_learning():
    for episode in range(num_episodes):
        state = start_state
        total_reward = 0
        
        for step in range(max_steps_per_episode):
            action = choose_action(state)
            next_state = take_action(state, action)
            reward = reward_function(next_state)
            
            # Update Q-value using the Q-learning formula
            state_x, state_y = state
            next_state_x, next_state_y = next_state
            action_index = actions.index(action)
            
            # Bellman equation: Q(s, a) = Q(s, a) + alpha * [reward + gamma * max(Q(s', a')) - Q(s, a)]
            max_future_q = np.max(q_table[next_state_x, next_state_y, :])
            q_table[state_x, state_y, action_index] += learning_rate * (reward + discount_factor * max_future_q - q_table[state_x, state_y, action_index])
            
            state = next_state
            total_reward += reward
            
            # If the agent reaches the goal, break the episode
            if state == goal_state:
                break
        
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1} completed")

# Visualization of learned policy (after training)
def visualize_policy():
    policy_grid = np.full(grid_size, '', dtype=object)
    for x in range(grid_size[0]):
        for y in range(grid_size[1]):
            best_action_index = np.argmax(q_table[x, y, :])
            best_action = actions[best_action_index]
            policy_grid[x, y] = best_action[0].upper()  # Show the first letter of the best action
            
    # Plotting the policy grid
    plt.figure(figsize=(6, 6))
    plt.imshow(np.zeros(grid_size), cmap="Blues", interpolation='none')
    for x in range(grid_size[0]):
        for y in range(grid_size[1]):
            plt.text(y, x, policy_grid[x, y], ha='center', va='center', color='black', fontsize=12)
    
    plt.title("Learned Policy (Q-learning)")
    plt.xticks(range(grid_size[1]))
    plt.yticks(range(grid_size[0]))
    plt.gca().invert_yaxis()
    plt.show()

# Train the agent using Q-learning
train_q_learning()

# Visualize the learned policy
visualize_policy()
