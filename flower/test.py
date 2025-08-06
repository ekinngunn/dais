import numpy as np
import matplotlib.pyplot as plt

# Replace these lists with your actual data
list1 = [5, 4, 3, 2, 1, 0.5, 0.2, 0.1, 0.05]
list5 = [5, 4.9, 4.1, 3.1, 2.1, 1.6, 1.1, 0.7, 0.3]



def calculate_convergence_rate(initial_error, final_error, num_iterations):
    # Ensure initial and final errors are positive values
    initial_error = abs(initial_error)
    final_error = abs(final_error)

    # Calculate the convergence rate
    convergence_rate = (final_error / initial_error) ** (1 / num_iterations)
    return convergence_rate

initial_error = 5.0  # Replace with the actual initial error
final_error = 0.05  # Replace with the actual final error
num_iterations = len(list5)  # Replace with the actual number of iterations

convergence_rate = calculate_convergence_rate(initial_error, final_error, num_iterations)
print(f"Convergence Rate: {convergence_rate}")

