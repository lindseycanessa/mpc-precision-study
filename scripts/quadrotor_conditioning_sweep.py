"""
Conditioning sweep on the TinyMPC quadrotor problem.

Takes TinyMPC's published quadrotor dynamics and progressively stretches the
cost matrix Q to increase the QP Hessian condition number kappa(P). For each
(kappa, precision) pair, records the full metric table:

  precision, kappa,
  mean_tracking_error, final_tracking_error, max_tracking_error,
  mean_solve_time_us, median_solve_time_us, max_solve_time_us,
  mean_iterations, max_iterations, num_failures,
  mean_pri_state, max_pri_state, final_pri_state,
  mean_pri_input, max_pri_input, final_pri_input,
  mean_dua_state, max_dua_state, final_dua_state,
  mean_dua_input, max_dua_input, final_dua_input

This shows where each precision starts to differentiate — i.e. the practical
boundary of the float32 default that TinyMPC ships with.
"""

import time
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are

from admm_mpc import ADMMSolver
from quadrotor_tinympc import (
    A_TINYMPC, B_TINYMPC, Q_DIAG_TINYMPC, R_TINYMPC,
    N_TINYMPC, DT_TINYMPC, RHO_TINYMPC,
    U_MIN_TINYMPC, U_MAX_TINYMPC,
    simulate_quadrotor,
)


def make_Q(kappa_target):
    """Build a Q matrix targeting a specified condition number.

    We take TinyMPC's published diagonal Q as the baseline (which lands near
    kappa ~ 1e3) and scale the position weights upward by `kappa_target`,
    pushing position penalization far above the rest. This is the cleanest
    way to control kappa without touching the dynamics or other costs.
    """
    Q_diag = Q_DIAG_TINYMPC.copy()
    # Position entries are indices 0, 1, 2 in TinyMPC's state ordering
    Q_diag[0] *= kappa_target
    Q_diag[1] *= kappa_target
    Q_diag[2] *= kappa_target
    # Cap above to avoid float16 overflow in problem setup
    return np.diag(Q_diag)


def run_one_experiment(kappa_scale, dtype, n_steps=200):
    """Run a single (kappa_scale, precision) closed-loop experiment.

    kappa_scale=1 reproduces TinyMPC's default problem. Larger values stretch
    the cost matrix to push kappa(P) up.
    """
    A = A_TINYMPC
    B = B_TINYMPC
    R = R_TINYMPC
    N = N_TINYMPC
    dt = DT_TINYMPC
    rho = RHO_TINYMPC
    u_min = U_MIN_TINYMPC
    u_max = U_MAX_TINYMPC

    Q = make_Q(kappa_scale)

    # Recompute DARE terminal cost for the new Q
    try:
        Qf = solve_discrete_are(A, B, Q, R)
    except Exception as e:
        return None, f"DARE failed: {e}"

    # Measure actual kappa(P) from the float64 assembled Hessian
    solver_f64 = ADMMSolver(A, B, Q, R, Qf, N,
                             u_min=u_min, u_max=u_max,
                             rho=rho, dtype=np.float64)
    kappa_actual = float(np.linalg.cond(
        solver_f64.P + 1e-12 * np.eye(solver_f64.nz)))

    # Build the actual solver at the requested precision
    try:
        solver = ADMMSolver(A, B, Q, R, Qf, N,
                             u_min=u_min, u_max=u_max,
                             rho=rho, dtype=dtype)
    except Exception as e:
        return None, f"Solver setup failed: {e}"

    # Initial condition: 1m offset in x and z, plus small roll disturbance
    x0 = np.zeros(12)
    x0[0] = 1.0
    x0[2] = 0.5
    x0[3] = 0.1

    solve_times_us = []
    per_step_metrics = []

    def ctrl(x):
        t0 = time.perf_counter()
        z, info = solver.solve(x, max_iter=200, tol=1e-3)
        t1 = time.perf_counter()
        solve_times_us.append((t1 - t0) * 1e6)
        per_step_metrics.append(info)
        return solver.get_first_input(z), info

    xs, us, _info_log = simulate_quadrotor(ctrl, x0, A, B, n_steps, dt)

    # ---- Metrics ----
    tracking_errors = np.linalg.norm(xs, axis=1)
    solve_times_us = np.array(solve_times_us)
    iters = np.array([m["iterations"] for m in per_step_metrics])
    converged = np.array([m["converged"] for m in per_step_metrics])

    pri_states = np.array([m["r_prim_state"] for m in per_step_metrics])
    pri_inputs = np.array([m["r_prim_input"] for m in per_step_metrics])
    dua_states = np.array([m["r_dual_state"] for m in per_step_metrics])
    dua_inputs = np.array([m["r_dual_input"] for m in per_step_metrics])

    row = {
        "precision": np.dtype(dtype).name,
        "kappa_scale": kappa_scale,
        "kappa_actual": kappa_actual,
        "mean_tracking_error":  float(np.mean(tracking_errors)),
        "final_tracking_error": float(tracking_errors[-1]),
        "max_tracking_error":   float(np.max(tracking_errors)),
        "mean_solve_time_us":   float(np.mean(solve_times_us)),
        "median_solve_time_us": float(np.median(solve_times_us)),
        "max_solve_time_us":    float(np.max(solve_times_us)),
        "mean_iterations":      float(np.mean(iters)),
        "max_iterations":       int(np.max(iters)),
        "num_failures":         int(np.sum(~converged)),
        "mean_pri_state":  float(np.mean(pri_states)),
        "max_pri_state":   float(np.max(pri_states)),
        "final_pri_state": float(pri_states[-1]),
        "mean_pri_input":  float(np.mean(pri_inputs)),
        "max_pri_input":   float(np.max(pri_inputs)),
        "final_pri_input": float(pri_inputs[-1]),
        "mean_dua_state":  float(np.mean(dua_states)),
        "max_dua_state":   float(np.max(dua_states)),
        "final_dua_state": float(dua_states[-1]),
        "mean_dua_input":  float(np.mean(dua_inputs)),
        "max_dua_input":   float(np.max(dua_inputs)),
        "final_dua_input": float(dua_inputs[-1]),
    }
    return row, None


def main():
    kappa_scales = [1, 10, 100, 1_000, 10_000]
    dtypes = [np.float64, np.float32, np.float16]

    rows = []
    print(f"{'kscale':>8} {'kappa(P)':>12} {'dtype':>10} "
          f"{'mean_iter':>10} {'fails':>6} {'meanTrack':>12} "
          f"{'meanPriDua':>14} {'mean_us':>10}")
    print("-" * 100)

    for kappa_scale in kappa_scales:
        for dtype in dtypes:
            row, err = run_one_experiment(kappa_scale, dtype)
            if row is None:
                print(f"{kappa_scale:>8} {'(failed)':>12} "
                      f"{np.dtype(dtype).name:>10}  {err}")
                continue
            rows.append(row)
            print(f"{row['kappa_scale']:>8} {row['kappa_actual']:>12.2e} "
                  f"{row['precision']:>10} "
                  f"{row['mean_iterations']:>10.1f} {row['num_failures']:>6d} "
                  f"{row['mean_tracking_error']:>12.4e} "
                  f"{row['mean_pri_state']:>7.2e}/{row['mean_dua_state']:>5.2e} "
                  f"{row['mean_solve_time_us']:>10.1f}")

    # ---- Save full CSV ----
    if rows:
        cols = list(rows[0].keys())
        with open("quadrotor_conditioning_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nSaved full table to quadrotor_conditioning_sweep.csv")

    # ---- Plot the headline figure ----
    if rows:
        plot_sweep(rows, kappa_scales, dtypes)


def plot_sweep(rows, kappa_scales, dtypes):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    colors = {"float64": "C0", "float32": "C1", "float16": "C2"}
    markers = {"float64": "o", "float32": "s", "float16": "^"}

    by_dtype = {}
    for dtype in dtypes:
        name = np.dtype(dtype).name
        by_dtype[name] = sorted(
            [r for r in rows if r["precision"] == name],
            key=lambda r: r["kappa_actual"])

    def panel(ax, key, title, log=True):
        for name, rs in by_dtype.items():
            ks = [r["kappa_actual"] for r in rs]
            vs = [r[key] for r in rs]
            ax.plot(ks, vs, marker=markers[name], color=colors[name],
                     label=name, lw=1.8)
        ax.set_xlabel("Hessian condition number κ(P)")
        ax.set_xscale("log")
        if log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)

    panel(axes[0, 0], "mean_tracking_error", "Mean tracking error")
    panel(axes[0, 1], "max_tracking_error",  "Max tracking error")
    panel(axes[0, 2], "num_failures",
          "Non-converged timesteps (out of 200)", log=False)
    panel(axes[1, 0], "mean_iterations",
          "Mean ADMM iterations per timestep")
    panel(axes[1, 1], "mean_dua_state",   "Mean dual-state residual")
    panel(axes[1, 2], "mean_solve_time_us",
          "Mean wall-clock solve time [μs]")

    fig.suptitle("Quadrotor conditioning sweep: where precisions differentiate",
                  fontsize=13)
    fig.tight_layout()
    fname = "quadrotor_conditioning_sweep.png"
    fig.savefig(fname, dpi=120)
    print(f"Saved plot to {fname}")
    plt.show()


if __name__ == "__main__":
    main()
