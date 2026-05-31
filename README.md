# Enzyme Inhibition Framework (EIF)

[![PyPI version](https://img.shields.io/pypi/v/enzyme-inhibition-framework.svg?color=emerald)](https://pypi.org/project/enzyme-inhibition-framework/)
[![Build Status](https://img.shields.io/github/actions/workflow/status/Namanski/Enzyme-Inhibition-Framework/ci.yml?branch=main)](https://github.com/Namanski/Enzyme-Inhibition-Framework/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python Versions](https://img.shields.io/pypi/pyversions/enzyme-inhibition-framework.svg)](https://pypi.org/project/enzyme-inhibition-framework/)

The **Enzyme Inhibition Framework (EIF)** is a robust, high-performance Python library designed for biophysicists, biochemists, and pharmacologists. It simplifies the mathematical modeling, global parameter optimization, and publication-ready visualization of enzyme-catalyzed reactions under various inhibition regimes.

Whether analyzing single-assay diagnostic runs or mining high-throughput screening (HTS) datasets, EIF provides Pythonic interfaces to fit non-linear kinetic equations, perform statistical model selection, and generate standard diagnostic plots.

---

## Key Features

- **Global Kinetic Fitting**: Multi-variable non-linear regression using the Levenberg-Marquardt algorithm or robust trust-region solvers to fit $v$ vs. $[S]$ and $[I]$ simultaneously.
- **Multiple Inhibition Mechanisms**: Native support for standard reversible inhibition models:
  - **Competitive**: Inhibitor binds exclusively to the free enzyme ($E$).
  - **Uncompetitive**: Inhibitor binds exclusively to the enzyme-substrate complex ($ES$).
  - **Non-Competitive / Mixed**: Inhibitor binds both $E$ and $ES$ with equal ($\alpha = 1$) or unequal ($\alpha \neq 1$) affinity.
  - **Substrate Inhibition**: High substrate concentrations self-inhibit reaction rates.
- **Automated Model Selection**: Automated computation of Akaike Information Criterion (AIC), Bayesian Information Criterion (BIC), and Adjusted $R^2$ to statistically identify the most likely thermodynamic inhibition mechanism.
- **Publication-Ready Figures**: Automated generation of standard biophysical plots:
  - **Michaelis-Menten Curves** (Velocity vs. Substrate Concentration)
  - **Lineweaver-Burk Double Reciprocal Plots** ($1/v$ vs. $1/[S]$)
  - **Eadie-Hofstee Plots** ($v$ vs. $v/[S]$)
  - **Dose-Response / $IC_{50}$ Curves** (Relative activity vs. $\log[I]$)
- **High-Throughput Parsing**: Integrates smoothly with `pandas` for processing microplate reader formats (e.g., 96-well, 384-well) with custom plate layout maps.

---

## Installation

EIF is packaged and hosted on PyPI. Install it along with its scientific dependencies (NumPy, SciPy, Matplotlib, Pandas):

```bash
pip install enzyme-inhibition-framework
```

For developer installations, clone the repository and install in editable mode with development dependencies:

```bash
git clone https://github.com/Namanski/Enzyme-Inhibition-Framework.git
cd Enzyme-Inhibition-Framework
pip install -e .[dev]
```

---

## Quick Start Guide

Here is a simple example showing how to initialize kinetic data, fit a competitive inhibition model, and review the thermodynamic parameters.

```python
import numpy as np
import pandas as pd
from enzyme_inhibition import KineticDataset, InhibitionFitter, PlotGenerator

# 1. Prepare kinetic data
# Substrate concentrations (mM), Inhibitor concentrations (uM), Initial Velocities (uM/min)
data = {
    "substrate": [0.5, 1.0, 2.0, 5.0, 10.0, 0.5, 1.0, 2.0, 5.0, 10.0],
    "inhibitor": [0.0, 0.0, 0.0, 0.0, 0.0,  5.0, 5.0, 5.0, 5.0, 5.0],
    "rate":      [1.2, 2.1, 3.2, 4.4, 4.9,  0.6, 1.1, 2.0, 3.5, 4.3]
}
df = pd.DataFrame(data)

# 2. Wrap into a KineticDataset object
dataset = KineticDataset(
    df, 
    substrate_col="substrate", 
    inhibitor_col="inhibitor", 
    rate_col="rate"
)

# 3. Fit competitive, non-competitive, and uncompetitive models to contrast
fitter = InhibitionFitter(dataset)
results = fitter.fit_all()

# 4. Review model parameters and statistics
for model_name, res in results.items():
    print(f"=== Model: {model_name} ===")
    print(f"Vmax:  {res.vmax:.3f} +/- {res.stderr_vmax:.3f} uM/min")
    print(f"Km:    {res.km:.3f} +/- {res.stderr_km:.3f} mM")
    print(f"Ki:    {res.ki:.3f} +/- {res.stderr_ki:.3f} uM")
    print(f"R2:    {res.r_squared:.4f}")
    print(f"AIC:   {res.aic:.2f}\n")

# 5. Determine the statistically optimal model
best_model = fitter.get_best_model()
print(f"The statistically favored model is: {best_model.name}")
```

---

## Detailed Model Mathematics

EIF evaluates initial reaction velocities ($v$) as a function of substrate concentration ($[S]$) and inhibitor concentration ($[I]$) based on standard steady-state equations:

### 1. Competitive Inhibition
The inhibitor binds strictly to the active site ($E$).
$$v = \frac{V_{max} \cdot [S]}{K_m \cdot \left(1 + \frac{[I]}{K_i}\right) + [S]}$$

### 2. Uncompetitive Inhibition
The inhibitor binds exclusively to the enzyme-substrate complex ($ES$).
$$v = \frac{V_{max} \cdot [S]}{K_m + [S] \cdot \left(1 + \frac{[I]}{K_{i}'}\right)}$$

### 3. Non-Competitive / Mixed Inhibition
The inhibitor binds both $E$ and $ES$. Here, $\alpha$ accounts for the ratio of dissociation constants ($\alpha = K_i'/K_i$):
$$v = \frac{V_{max} \cdot [S]}{K_m \cdot \left(1 + \frac{[I]}{K_i}\right) + [S] \cdot \left(1 + \frac{[I]}{\alpha K_i}\right)}$$
*Note: In pure non-competitive inhibition, $\alpha = 1$.*

---

## Graphical Generation

You can effortlessly render publication-quality plots. EIF automatically overlays the fitted mathematical function over raw scatter points with standard errors.

```python
# Generate composite kinetic plots
plotter = PlotGenerator(fitter)

# 1. Plot Michaelis-Menten curves
plotter.plot_michaelis_menten(save_path="michaelis_menten.png", style="publication")

# 2. Plot Lineweaver-Burk double reciprocal representation
plotter.plot_lineweaver_burk(save_path="lineweaver_burk.svg", x_limit=(-2, 5))
```

---

## API Reference

### `KineticDataset(data_frame, substrate_col, inhibitor_col, rate_col)`
- **Arguments**:
  - `data_frame` *(pandas.DataFrame)*: The target dataset.
  - `substrate_col` *(str)*: Column name of the substrate concentrations.
  - `inhibitor_col` *(str)*: Column name of the inhibitor concentrations.
  - `rate_col` *(str)*: Column name of initial reaction velocities or rates.

### `InhibitionFitter(dataset)`
- **Methods**:
  - `fit_model(model_type)`: Fit a specific model (`"competitive"`, `"uncompetitive"`, `"non-competitive"`, `"mixed"`). Returns a `FitResult` instance.
  - `fit_all()`: Run optimizations for all standard models. Returns a dictionary of model names mapped to `FitResult`s.
  - `get_best_model()`: Yields the highest scoring `FitResult` berdasarkan score criterion (AIC).

### `FitResult`
- **Properties**:
  - `vmax` *(float)*, `km` *(float)*, `ki` *(float)*: Fitted parameters.
  - `stderr_vmax` *(float)*, `stderr_km` *(float)*, `stderr_ki` *(float)*: Standard asymptotic errors.
  - `r_squared` *(float)*: Goodness-of-fit statistic.
  - `aic` *(float)*, `bic` *(float)*: Information criteria values.
  - `residuals` *(ndarray)*: Fitting errors.

---

## Contributing

We welcome contributions to EIF! If you would like to submit a feature, bug fix, or enhancements:

1. Fork the Repository.
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add support for partial competitive models'`).
4. Push to the Branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

Ensure you run tests before opening a PR:
```bash
pytest tests/
```

---

## License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

## Contact

Developed and maintained by the biophysics team at **Namanski/Enzyme-Inhibition-Framework**.
For support, scientific discussions, or issue reporting, please visit the [GitHub Issues page](https://github.com/Namanski/Enzyme-Inhibition-Framework/issues)
