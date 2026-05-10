# MPC Precision Study

This project studies how arithmetic precision affects ADMM-based model predictive control using TinyMPC.

We compare float32 and float64 on cartpole and quadrotor MPC examples.

Metrics:
- closed-loop tracking error
- solve time
- ADMM iterations
- solver failures
- primal and dual residuals

Main finding so far: float32 achieves nearly identical tracking and convergence behavior as float64 while reducing solve time.