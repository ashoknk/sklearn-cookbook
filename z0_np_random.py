import numpy as np

# 1. Set the seed to lock the random sequence
np.random.seed(42)

# 2. Generate random numbers
print("First batch:")
print("\t", np.random.rand(3))

# 3. Reset the seed to the same number
np.random.seed(42) #NOTE try different value as 44,56

# 4. Generate random numbers again
print("\nSecond batch (matches the first):")
print("\t", np.random.rand(3))
