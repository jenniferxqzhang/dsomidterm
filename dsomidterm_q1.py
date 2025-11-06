import numpy as np

def simulate_short_sighted_greedy():
    """
    Simulate the short-sighted greedy algorithm for Multi-Arm Bandit.
    Three arms: 1: N(50,4), 2: N(45,12), 3: N(52,25)
    """
    # Arm parameters: (mean, std_dev)
    arms = {
        1: (50, 2),    # N(50, 4) -> std = sqrt(4) = 2
        2: (45, np.sqrt(12)),  # N(45, 12) -> std = sqrt(12)
        3: (52, 5)     # N(52, 25) -> std = sqrt(25) = 5
    }
    
    total_reward = 0
    
    # Initialize: pick a random arm
    current_arm = np.random.choice([1, 2, 3])
    
    # Pull the arm once and observe reward
    mean, std = arms[current_arm]
    r_prev = np.random.normal(mean, std)
    total_reward += r_prev
    pulls_made = 1
    first_pull_of_arm = False  # Next pull will NOT be first for this arm
    
    # Greedy loop: repeat until 600 pulls total
    while pulls_made < 600:
        # Pull the current arm
        mean, std = arms[current_arm]
        r = np.random.normal(mean, std)
        total_reward += r
        pulls_made += 1
        
        # If this is the first pull since switching to this arm
        if first_pull_of_arm:
            r_prev = r
            first_pull_of_arm = False
            continue
        
        # Otherwise compare r to r_prev
        if r > r_prev:
            # Stay on current arm
            r_prev = r
        else:
            # Switch to a uniformly random other arm
            other_arms = [a for a in [1, 2, 3] if a != current_arm]
            current_arm = np.random.choice(other_arms)
            first_pull_of_arm = True
    
    return total_reward

# Run simulation 10,000 times
np.random.seed(99)  # For reproducibility
num_simulations = 10000
results = []

for i in range(num_simulations):
    reward = simulate_short_sighted_greedy()
    results.append(reward)

# Calculate expected value
expected_value = np.mean(results)
std_error = np.std(results) / np.sqrt(num_simulations)

print(f"Simulation Results (10,000 runs):")
print(f"=" * 50)
print(f"Expected Value: {expected_value:.2f}")
print(f"Standard Error: {std_error:.2f}")
print(f"95% CI: [{expected_value - 1.96*std_error:.2f}, {expected_value + 1.96*std_error:.2f}]")
print(f"Min Reward: {min(results):.2f}")
print(f"Max Reward: {max(results):.2f}")
print(f"Std Dev: {np.std(results):.2f}")
print(f"\nFor comparison:")
print(f"Explore-only expected value: {600 * 49:.2f}")
print(f"Always pick best arm (arm 3): {600 * 52:.2f}")
print(f"Always pick worst arm (arm 2): {600 * 45:.2f}")

# Run one detailed simulation to see what's happening
print(f"\n" + "=" * 50)
print(f"Sample trace of one simulation:")
print(f"=" * 50)

np.random.seed(123)
arms = {
    1: (50, 2),
    2: (45, np.sqrt(12)),
    3: (52, 5)
}

arm_pulls = {1: 0, 2: 0, 3: 0}
total_reward = 0
current_arm = np.random.choice([1, 2, 3])
mean, std = arms[current_arm]
r_prev = np.random.normal(mean, std)
total_reward += r_prev
arm_pulls[current_arm] += 1
first_pull_of_arm = False
num_switches = 0

for pull in range(1, 600):
    mean, std = arms[current_arm]
    r = np.random.normal(mean, std)
    total_reward += r
    arm_pulls[current_arm] += 1
    
    if first_pull_of_arm:
        r_prev = r
        first_pull_of_arm = False
    elif r <= r_prev:
        other_arms = [a for a in [1, 2, 3] if a != current_arm]
        current_arm = np.random.choice(other_arms)
        first_pull_of_arm = True
        num_switches += 1
    else:
        r_prev = r

print(f"Total reward: {total_reward:.2f}")
print(f"Arm pulls: Arm 1: {arm_pulls[1]}, Arm 2: {arm_pulls[2]}, Arm 3: {arm_pulls[3]}")
print(f"Number of switches: {num_switches}")
print(f"Average reward per pull: {total_reward/600:.2f}")