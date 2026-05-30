"""
GPU-aware conditioning sweep for the TinyMPC quadrotor problem.

IMPORTANT:
This driver only uses the GPU if your solver backend is actually CUDA/CuPy-based.
If admm_mpc.ADMMSolver is still NumPy/SciPy internally, passing np.float16 or cp.float16
will NOT use the Jetson GPU.

Expected GPU solver interface:
    from admm_mpc_gpu import ADMMSolverGPU
with methods:
    solve(x_gpu, max_iter=..., tol=...)
    get_first_input(z_gpu)

The simulator remains CPU-side; each closed-loop timestep copies the current state to GPU,
runs all ADMM iterations on GPU, synchronizes for accurate timing, then copies the first
control input back to CPU.
"""

import argparse
import csv
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are

from admm_mpc import ADMMSolver
from admm_mpc_gpu import ADMMSolverGPU
from quadrotor_tinympc import (
    A_TINYMPC, B_TINYMPC, Q_DIAG_TINYMPC, R_TINYMPC,
    N_TINYMPC, DT_TINYMPC, RHO_TINYMPC,
    U_MIN_TINYMPC, U_MAX_TINYMPC,
    simulate_quadrotor,
)


def import_cupy():
    try:
        import cupy as cp
        return cp
    except Exception as e:
        raise RuntimeError(
            "GPU backend requested, but CuPy could not be imported. "
            "Install a Jetson-compatible CuPy build, or run with --backend cpu. "
            f"Original error: {e}"
        )


def get_solver_class(backend):
    if backend == "cpu":
        return ADMMSolver
    try:
        from admm_mpc_gpu import ADMMSolverGPU
        return ADMMSolverGPU
    except Exception as e:
        raise RuntimeError(
            "GPU backend requested, but admm_mpc_gpu.ADMMSolverGPU was not found.\n"
            "You need to port ADMMSolver internals from NumPy to CuPy first.\n"
            "Driver changes alone cannot move ADMM linear algebra to the GPU.\n"
            f"Original import error: {e}"
        )


def dtype_name(dtype):
    # Works for both NumPy and CuPy dtypes.
    return np.dtype(dtype).name


def make_Q(kappa_target):
    Q_diag = Q_DIAG_TINYMPC.copy()
    Q_diag[0] *= kappa_target
    Q_diag[1] *= kappa_target
    Q_diag[2] *= kappa_target
    return np.diag(Q_diag)


def sync_if_gpu(backend, cp=None):
    if backend == "gpu":
        cp.cuda.Stream.null.synchronize()


def to_cpu(x, backend, cp=None):
    if backend == "gpu":
        return cp.asnumpy(x)
    return x


def to_backend_array(x, backend, dtype, cp=None):
    if backend == "gpu":
        return cp.asarray(x, dtype=dtype)
    return np.asarray(x, dtype=dtype)


def run_one_experiment(kappa_scale, dtype, backend="cpu", n_steps=200):
    cp = import_cupy() if backend == "gpu" else None
    SolverClass = get_solver_class(backend)

    A = A_TINYMPC
    B = B_TINYMPC
    R = R_TINYMPC
    N = N_TINYMPC
    dt = DT_TINYMPC
    rho = RHO_TINYMPC
    u_min = U_MIN_TINYMPC
    u_max = U_MAX_TINYMPC

    Q = make_Q(kappa_scale)

    try:
        # DARE remains CPU/float64. That is fine; it is setup-time, not ADMM runtime.
        Qf = solve_discrete_are(A, B, Q, R)
    except Exception as e:
        return None, f"DARE failed: {e}"

    # Always compute condition number using CPU float64 for a stable reference.
    solver_f64 = ADMMSolver(A, B, Q, R, Qf, N,
                            u_min=u_min, u_max=u_max,
                            rho=rho, dtype=np.float64)
    kappa_actual = float(np.linalg.cond(
        solver_f64.P + 1e-12 * np.eye(solver_f64.nz)))

    try:
        if backend == "gpu":
            # Convert problem data once during setup. ADMM iterations should stay on GPU.
            A_b = cp.asarray(A, dtype=dtype)
            B_b = cp.asarray(B, dtype=dtype)
            Q_b = cp.asarray(Q, dtype=dtype)
            R_b = cp.asarray(R, dtype=dtype)
            Qf_b = cp.asarray(Qf, dtype=dtype)
            u_min_b = cp.asarray(u_min, dtype=dtype)
            u_max_b = cp.asarray(u_max, dtype=dtype)
            solver = SolverClass(A_b, B_b, Q_b, R_b, Qf_b, N,
                                 u_min=u_min_b, u_max=u_max_b,
                                 rho=rho, dtype=dtype)
        else:
            solver = SolverClass(A, B, Q, R, Qf, N,
                                 u_min=u_min, u_max=u_max,
                                 rho=rho, dtype=dtype)
    except Exception as e:
        return None, f"Solver setup failed: {e}"

    x0 = np.zeros(12)
    x0[0] = 1.0
    x0[2] = 0.5
    x0[3] = 0.1

    solve_times_us = []
    per_step_metrics = []

    def ctrl(x_cpu):
        x_b = to_backend_array(x_cpu, backend, dtype, cp)

        sync_if_gpu(backend, cp)
        t0 = time.perf_counter()
        z_b, info = solver.solve(x_b, max_iter=200, tol=1e-3)
        sync_if_gpu(backend, cp)
        t1 = time.perf_counter()

        solve_times_us.append((t1 - t0) * 1e6)
        per_step_metrics.append(info)

        u_b = solver.get_first_input(z_b)
        u_cpu = to_cpu(u_b, backend, cp)
        return u_cpu, info

    xs, us, _info_log = simulate_quadrotor(ctrl, x0, A, B, n_steps, dt)

    tracking_errors = np.linalg.norm(xs, axis=1)
    solve_times_us = np.array(solve_times_us)
    iters = np.array([m["iterations"] for m in per_step_metrics])
    converged = np.array([m["converged"] for m in per_step_metrics])

    pri_states = np.array([m["r_prim_state"] for m in per_step_metrics], dtype=float)
    pri_inputs = np.array([m["r_prim_input"] for m in per_step_metrics], dtype=float)
    dua_states = np.array([m["r_dual_state"] for m in per_step_metrics], dtype=float)
    dua_inputs = np.array([m["r_dual_input"] for m in per_step_metrics], dtype=float)

    row = {
        "backend": backend,
        "precision": dtype_name(dtype),
        "kappa_scale": kappa_scale,
        "kappa_actual": kappa_actual,
        "mean_tracking_error": float(np.mean(tracking_errors)),
        "final_tracking_error": float(tracking_errors[-1]),
        "max_tracking_error": float(np.max(tracking_errors)),
        "mean_solve_time_us": float(np.mean(solve_times_us)),
        "median_solve_time_us": float(np.median(solve_times_us)),
        "max_solve_time_us": float(np.max(solve_times_us)),
        "mean_iterations": float(np.mean(iters)),
        "max_iterations": int(np.max(iters)),
        "num_failures": int(np.sum(~converged)),
        "mean_pri_state": float(np.mean(pri_states)),
        "max_pri_state": float(np.max(pri_states)),
        "final_pri_state": float(pri_states[-1]),
        "mean_pri_input": float(np.mean(pri_inputs)),
        "max_pri_input": float(np.max(pri_inputs)),
        "final_pri_input": float(pri_inputs[-1]),
        "mean_dua_state": float(np.mean(dua_states)),
        "max_dua_state": float(np.max(dua_states)),
        "final_dua_state": float(dua_states[-1]),
        "mean_dua_input": float(np.mean(dua_inputs)),
        "max_dua_input": float(np.max(dua_inputs)),
        "final_dua_input": float(dua_inputs[-1]),
    }
    return row, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    if args.backend == "gpu":
        cp = import_cupy()
        dtypes = [cp.float32, cp.float16]
        print("Using GPU backend. Make sure admm_mpc_gpu.ADMMSolverGPU is CuPy-based.")
    else:
        dtypes = [np.float64, np.float32, np.float16]

    kappa_scales = [1, 10, 100, 1_000, 10_000]
    rows = []

    print(f"{'backend':>8} {'kscale':>8} {'kappa(P)':>12} {'dtype':>10} "
          f"{'mean_iter':>10} {'fails':>6} {'meanTrack':>12} "
          f"{'meanPriDua':>14} {'mean_us':>10}")
    print("-" * 110)

    for kappa_scale in kappa_scales:
        for dtype in dtypes:
            row, err = run_one_experiment(kappa_scale, dtype,
                                          backend=args.backend,
                                          n_steps=args.steps)
            if row is None:
                print(f"{args.backend:>8} {kappa_scale:>8} {'(failed)':>12} "
                      f"{dtype_name(dtype):>10}  {err}")
                continue
            rows.append(row)
            print(f"{row['backend']:>8} {row['kappa_scale']:>8} {row['kappa_actual']:>12.2e} "
                  f"{row['precision']:>10} "
                  f"{row['mean_iterations']:>10.1f} {row['num_failures']:>6d} "
                  f"{row['mean_tracking_error']:>12.4e} "
                  f"{row['mean_pri_state']:>7.2e}/{row['mean_dua_state']:>5.2e} "
                  f"{row['mean_solve_time_us']:>10.1f}")

    if rows:
        fname = f"quadrotor_conditioning_sweep_{args.backend}.csv"
        cols = list(rows[0].keys())
        with open(fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nSaved full table to {fname}")


if __name__ == "__main__":
    main()
