# Early Exit BERT with EffNLP

This repository contains an implementation of Early Exit BERT, designed for efficient NLP inference. It allows the model to exit early at intermediate layers if it is confident enough, saving computation time.

## Directory Structure

- `src/`: Contains the modular python code.
    - `model.py`: Definition of `BertMultiExit`.
    - `train.py`: Training and evaluation loops.
    - `inference.py`: Inference policies (Entropy, Margin).
    - `utils.py`: Helper functions.
    - `visualization.py`: Plotting tools.
- `plots/`: Generated plots and figures.
- `Early_exit_EFFNLP.ipynb`: Jupyter notebook demonstrating usage.

## Installation

1.  Clone the repository.
2.  Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

You can run the provided Jupyter notebook `Early_exit_EFFNLP.ipynb` to see the model in action.

Alternatively, you can import the modules in your own scripts:

```python
from src.model import BertMultiExit
model = BertMultiExit("bert-base-uncased", exit_layers=[2, 6])
```

## Results

The following plots demonstrate the performance of the Early Exit BERT model.

### 1. Accuracy vs. Compute Trade-off
This plot illustrates the trade-off between model accuracy and computational cost (measured in average layers or latency). By adjusting the exit threshold (entropy or margin), we can achieve a significant speedup with minimal loss in accuracy.

![Trade-off Curve](plots/fig_tradeoff.png)

### 2. Exit Distribution
The histograms show the distribution of samples exiting at different layers. A good policy will allow "easy" samples to exit early (at lower layers) while forcing "hard" samples to go deeper.

**Margin-based Policy:**
![Exit Histogram (Margin)](plots/fig_exit_hist_margin.png)

### 3. Reliability Analysis
Reliability diagrams check if the model's confidence corresponds to its actual accuracy. A well-calibrated model should follow the diagonal line.

![Reliability Curve](plots/fig_reliability.png)
