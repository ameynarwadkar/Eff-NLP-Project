
import numpy as np
import subprocess

def sh(cmd):
    """Run a shell command and print output."""
    try:
        output = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT)
        print(output.decode())
    except subprocess.CalledProcessError as e:
        print(e.output.decode())

def entropy_np(p):
    """Compute entropy of a probability distribution (numpy version)."""
    # Clip probabilities to avoid log(0)
    p = np.clip(p, 1e-10, 1.0)
    return -np.sum(p * np.log(p), axis=-1)
