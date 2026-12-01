# Matrices in Geodesy: Least-Squares Adjustment Examples
Three worked examples of least-squares adjustment in Python, written for geodesy and surveying in Geomatics MSc student. They use the parametric (observation equation) model and only need NumPy.
## Contents
| # | Example | Type | What it shows |
|---|---------|------|---------------|
| 1 | Leveling network | Linear, weighted | Adjusting heights of B, C, D from 6 height-difference observations, with weights = 1 / line length |
| 2 | Straight-line fit `y = a + b*t` | Linear, unweighted | A GNSS station coordinate drifting over time; the slope is the velocity (mm/year) |
| 3 | Trilateration | Non-linear, iterative | Position of a new point from 4 distances to known stations, using Taylor linearisation and Gauss-Newton iteration, plus an error ellipse |
## The mathematics
All three examples share one general function, `adjust(A, L, W)`:
| Quantity | Formula |
|----------|---------|
| Observation equations | `v = A x - L` |
| Weighted solution | `x = (AᵀWA)⁻¹ AᵀWL` |
| Residuals | `v = A x - L` |
| Reference variance | `s0² = vᵀWv / (n - u)` |
| Cofactor matrix of unknowns | `Qxx = (AᵀWA)⁻¹` |
| Covariance matrix | `Cxx = s0² · Qxx` |
where `n` is the number of observations and `u` the number of unknowns (so `n - u` is the redundancy).
For the non-linear trilateration problem, the distance equations are linearised about approximate coordinates. The Jacobian is rebuilt and corrections are applied until they fall below 1e-8 m. The error ellipse is derived from the eigenvalues and eigenvectors of the final covariance matrix.
## Requirements
- Python 3.15+
- NumPy
pip install numpy
## Usage
python geodesy_least_squares.py
Or without installing anything permanently, using [uv](https://github.com/astral-sh/uv):
uv run --with numpy geodesy_least_squares.py
## What the script prints
- **Example 1:** redundancy, adjusted heights, residuals (mm), unit-weight standard deviation and standard deviations of the heights
- **Example 2:** intercept and slope with their standard deviations, residuals and `s0`
- **Example 3:** the position at each iteration with the size of the correction, then the final coordinates, residuals, `s0`, standard deviations and error ellipse (semi-axes and orientation)
## Practice ideas
1. In Example 1, change one weight or add a gross error (for example +0.050 m to observation 3) and see which residual grows.
2. In Example 2, add a quadratic term (a `t**2` column in `A`) and compare `s0`.
3. In Example 3, drop one distance (redundancy 1) or add a fifth station.
4. Print the normal matrix `N = AᵀWA` and check that `AᵀWv ≈ 0`.
## Why this repo
Least squares sits at the core of geodetic network adjustment, GNSS processing, and coordinate and height system work. Keeping the code short and general makes it easy to see how the same matrix machinery handles leveling, regression and positioning.
## License
MIT (add a `LICENSE` file to the repository).
