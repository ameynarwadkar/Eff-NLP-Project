
import matplotlib.pyplot as plt
import numpy as np

def plot_tradeoff(layers_x, acc_y, layers_x2=None, acc_y2=None, title="Accuracy vs Layers"):
    """Plot trade-off curve."""
    plt.figure(figsize=(8, 6))
    plt.plot(layers_x, acc_y, marker='o', label='Method 1')
    if layers_x2 and acc_y2:
        plt.plot(layers_x2, acc_y2, marker='x', label='Method 2')
    plt.xlabel("Average Layers / Compute")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_exit_hist(exit_counts, title="Exit Distribution"):
    """Plot histogram of exit layers."""
    layers = list(exit_counts.keys())
    counts = list(exit_counts.values())
    
    plt.figure(figsize=(8, 6))
    plt.bar([str(l) for l in layers], counts)
    plt.xlabel("Exit Layer")
    plt.ylabel("Count")
    plt.title(title)
    plt.show()
