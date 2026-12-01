"""
Matrices in geodesy: three worked least-squares examples
---------------------------------------------------------
Model (parametric / observation equations):   v = A x - L
Weighted solution:      x   = (A^T W A)^-1 A^T W L
Residuals:              v   = A x - L
Reference variance:     s0^2 = (v^T W v) / (n - u)      n = observations, u = unknowns
Cofactor of unknowns:   Qxx = (A^T W A)^-1
Covariance:             Cxx = s0^2 * Qxx

Run:   python geodesy_least_squares.py
Needs: numpy   (pip install numpy   or   uv run --with numpy geodesy_least_squares.py)
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def adjust(A, L, W=None):
    """General weighted least-squares adjustment. Returns x, v, s0, Qxx, Cxx, dof."""
    n, u = A.shape
    W = np.eye(n) if W is None else W
    N = A.T @ W @ A                 # normal matrix
    t = A.T @ W @ L                 # right-hand side
    x = np.linalg.solve(N, t)       # unknowns
    v = A @ x - L                   # residuals
    dof = n - u                     # redundancy
    s0_sq = float(v.T @ W @ v) / dof
    Qxx = np.linalg.inv(N)
    Cxx = s0_sq * Qxx
    return x, v, np.sqrt(s0_sq), Qxx, Cxx, dof


# ---------------------------------------------------------------------------
# EXAMPLE 1: Leveling network (linear, weighted)
# Benchmark A is fixed (H_A = 100.000 m). Unknowns: heights of B, C, D.
# 6 height-difference observations, weights = 1 / line length (km).
# ---------------------------------------------------------------------------
def example1_leveling():
    print("=" * 60)
    print("EXAMPLE 1: Leveling network (weighted)")
    print("=" * 60)
    H_A = 100.000

    # Observation equations; unknown vector x = [H_B, H_C, H_D]
    #  1) B - A = +10.512     2) C - B = +5.230     3) C - A = +15.755
    #  4) D - C = -3.105      5) D - A = +12.640    6) D - B = +2.120
    A = np.array([
        [ 1,  0, 0],
        [-1,  1, 0],
        [ 0,  1, 0],
        [ 0, -1, 1],
        [ 0,  0, 1],
        [-1,  0, 1],
    ], dtype=float)

    # L = observed difference (+ H_A where A is involved)
    L = np.array([H_A + 10.512, 5.230, H_A + 15.755, -3.105, H_A + 12.640, 2.120])

    lengths_km = np.array([1.0, 1.5, 2.0, 1.0, 2.5, 2.0])
    W = np.diag(1.0 / lengths_km)

    x, v, s0, Qxx, Cxx, dof = adjust(A, L, W)
    print(f"Redundancy (n-u)        : {dof}")
    print(f"Adjusted heights B,C,D  : {x} m")
    print(f"Residuals v (mm)        : {v * 1000}")
    print(f"s0 (unit weight, m)     : {s0:.5f}")
    print(f"Std. dev. of heights (mm): {np.sqrt(np.diag(Cxx)) * 1000}")
    print()


# ---------------------------------------------------------------------------
# EXAMPLE 2: Straight-line fit y = a + b*t (linear regression as adjustment)
# e.g. a GNSS station's easting drifting with time (velocity = b).
# ---------------------------------------------------------------------------
def example2_line_fit():
    print("=" * 60)
    print("EXAMPLE 2: Line fit  y = a + b*t")
    print("=" * 60)
    t = np.array([0, 1, 2, 3, 4, 5], dtype=float)           # years
    y = np.array([2.1, 4.3, 5.8, 8.2, 9.9, 12.1])           # mm

    A = np.column_stack([np.ones_like(t), t])               # [1  t]
    x, v, s0, Qxx, Cxx, dof = adjust(A, y)

    a, b = x
    sa, sb = np.sqrt(np.diag(Cxx))
    print(f"Intercept a = {a:.4f} +/- {sa:.4f} mm")
    print(f"Slope     b = {b:.4f} +/- {sb:.4f} mm/year")
    print(f"Residuals v : {v}")
    print(f"s0 = {s0:.4f} mm,  redundancy = {dof}")
    print()


# ---------------------------------------------------------------------------
# EXAMPLE 3: Trilateration - position of a point from distances (non-linear)
# Linearise with Taylor series, iterate (Gauss-Newton) until corrections vanish.
# Unknowns: X, Y of the new point. Observed: 4 distances to known stations.
# ---------------------------------------------------------------------------
def example3_trilateration():
    print("=" * 60)
    print("EXAMPLE 3: Trilateration (non-linear, iterative)")
    print("=" * 60)
    stations = np.array([[0.0, 0.0],
                         [100.0, 0.0],
                         [100.0, 100.0],
                         [0.0, 100.0]])
    d_obs = np.array([72.115, 84.849, 72.108, 56.574])      # metres

    x = np.array([50.0, 50.0])                              # approximate start (X0, Y0)

    for it in range(1, 10):
        dx = x[0] - stations[:, 0]
        dy = x[1] - stations[:, 1]
        d_calc = np.hypot(dx, dy)

        A = np.column_stack([dx / d_calc, dy / d_calc])     # Jacobian: d(d)/dX, d(d)/dY
        L = d_calc - d_obs                                  # computed - observed

        # solve A*delta = L in the least-squares sense -> x_new = x - delta
        delta, v, s0, Qxx, Cxx, dof = adjust(A, L)
        x = x - delta
        print(f"Iteration {it}: X = {x[0]:.4f}, Y = {x[1]:.4f}, |corr| = {np.linalg.norm(delta):.2e}")
        if np.linalg.norm(delta) < 1e-8:
            break

    print(f"\nFinal position  : X = {x[0]:.4f} m, Y = {x[1]:.4f} m")
    print(f"Residuals v (mm): {v * 1000}")
    print(f"s0 = {s0 * 1000:.2f} mm, redundancy = {dof}")

    # Error ellipse from the eigenvalues of the covariance matrix
    eigval, eigvec = np.linalg.eigh(Cxx)
    a_semi, b_semi = np.sqrt(eigval[::-1])                  # major, minor semi-axes
    theta = np.degrees(np.arctan2(eigvec[0, 1], eigvec[1, 1]))
    print(f"Std. dev. X, Y (mm): {np.sqrt(np.diag(Cxx)) * 1000}")
    print(f"Error ellipse semi-axes (mm): a = {a_semi * 1000:.2f}, b = {b_semi * 1000:.2f}")
    print(f"Ellipse orientation of major axis: {theta % 180:.1f} deg from the X axis")
    print()


if __name__ == "__main__":
    example1_leveling()
    example2_line_fit()
    example3_trilateration()

# ---------------------------------------------------------------------------
# PRACTICE IDEAS
# 1. In Example 1, change one weight or add a gross error (e.g. +0.050 m to obs 3)
#    and see which residual grows.
# 2. In Example 2, add a quadratic term (column t**2 in A) and compare s0.
# 3. In Example 3, drop one distance (redundancy 1) or add a fifth station.
# 4. Print the normal matrix N = A.T @ W @ A and check that A.T @ W @ v is ~ 0.
# ---------------------------------------------------------------------------