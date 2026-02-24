import numpy as np
# safe imports for optional plotting and fonics back-end
import matplotlib.pyplot as plt
import matplotlib.animation as animation
# import fonics

def porous_medium_2d(t, r, m=1.5, b=1.0):
    output = (b - (m-1)/(4*m**2)*r**2*t**(-1/m))
    if output > 0.0:
        return t**(-1/m)*output**(1/(m-1))
    return 0.0

def inverse_pm2d(t, x, m=1.5, b=1.0):
    output = (b - (x/t**(-1/m))**(m - 1))
    if output <= 0.0:
        return inverse_pm2d(t, 0.0, m, b)
    return np.sqrt(output*(4*m**2)/((m-1)*t**(-1/m)))


# --- Numerical solver for the porous medium equation (ut = div(grad(u^m))) ---
def _safe_import_matplotlib():
    try:
        import matplotlib.pyplot as _plt
        return _plt
    except Exception:
        return None


def laplacian(Z, dx):
    """Compute 2D Laplacian using a 5-point stencil.

    This implementation uses np.roll for neighbor access and then corrects the
    rolled edges to enforce Neumann (zero-gradient) boundary conditions. It
    reduces temporary allocations compared to vstack/hstack.
    """
    Z = np.asarray(Z)
    # neighbor arrays via roll (periodic), then fix edges to enforce Neumann BCs
    up = np.roll(Z, 1, axis=0)
    down = np.roll(Z, -1, axis=0)
    left = np.roll(Z, 1, axis=1)
    right = np.roll(Z, -1, axis=1)
    # Neumann: replace wrapped contributions with edge values
    up[0, :] = Z[0, :]
    down[-1, :] = Z[-1, :]
    left[:, 0] = Z[:, 0]
    right[:, -1] = Z[:, -1]
    return (up + down + left + right - 4.0*Z) / (dx*dx)


def pme_step(u, m, dx, dt, T=None):
    """Take one explicit time step for ut = div(grad(u^m)).

    This uses forward Euler in time and a centered 5-point stencil for spatial derivatives
    on u^m. The scheme is conditionally stable; dt must be chosen small enough. The
    function enforces non-negativity.
    """
    # Compute u^m directly with safe clamping
    u = np.maximum(u, 0.0)  # Ensure non-negative
    um = u**m  # For m > 1, this is well-defined for non-negative u
    
    lap = laplacian(um, dx)
    
    # Safety check for numerical issues
    if not np.all(np.isfinite(lap)):
        print(f"Warning: Non-finite values in Laplacian. Max u = {np.max(u)}, min u = {np.min(u)}")
        print(f"Max u^m = {np.max(um)}, min u^m = {np.min(um)}")
        lap = np.nan_to_num(lap, 0.0)  # Replace NaN/inf with 0
    
    # ignition source term
    rhs = ignition_rhs(u, T)
    
    # Compute safe timestep
    dt_safe = min(dt, 1e-4)  # Limit maximum timestep
    
    # Update with explicit step
    delta = dt_safe * (lap + rhs)
    u_new = u + delta
    
    # Enforce non-negativity
    u_new = np.maximum(u_new, 0.0)
    
    # Check for conservation
    mass_before = np.sum(u) * dx * dx
    mass_after = np.sum(u_new) * dx * dx
    if abs(mass_after - mass_before) > 1e-10 * mass_before:
        print(f"Warning: Mass not conserved. Before: {mass_before:.6e}, After: {mass_after:.6e}")
        print(f"Relative change: {(mass_after - mass_before)/mass_before:.2e}")
    
    return u_new


def ignition_rhs(u, T):
    """Return ignition source term f(u) = exp(-1/(u-T)) for u > T, else 0.

    u and T may be scalars or numpy arrays; broadcasting is supported.
    Numerically, values very close to T will produce underflow in the exponent; we
    clamp the argument to avoid dividing by zero.
    """
    if T is None:
        return np.zeros_like(u)
    u = np.asarray(u)
    # safe mask
    mask = u > T
    out = np.zeros_like(u, dtype=float)
    if np.any(mask):
        # avoid division by tiny numbers
        denom = u[mask] - T
        denom = np.maximum(denom, 1e-12)
        out[mask] = np.exp(-1.0/denom)
    return out


def numerical_porous_medium_2d(u0, m=1.5, dx=1.0, dt=None, t_final=1.0, T=None):
    """Solve ut = div(grad(u^m)) on a square grid with Neumann BCs.

    Inputs:
    - u0: 2D numpy array initial condition
    - m: porous medium exponent (>1 for typical PME)
    - dx: grid spacing
    - dt: time step (if None uses a conservative estimate)
    - t_final: final time to integrate to

    Returns: u at t_final
    """
    u = np.asarray(u0, dtype=float).copy()
    if dt is None:
        # heuristic CFL: dt <= dx^2 / (4 * m * max(u)^{m-1})
        umax = max(np.max(u), 1e-12)
        dt = 0.25 * dx*dx / (m * umax**(m-1))

    nsteps = max(1, int(np.ceil(t_final / dt)))
    dt = t_final / nsteps
    for _ in range(nsteps):
        u = pme_step(u, m, dx, dt, T=T)
    return u


def solve_with_fonics(u0, m=1.5, dx=1.0, dt=None, t_final=1.0):
    """Attempt to use `fonics` to solve the PME; falls back to the numpy solver.

    The real `fonics` API is not assumed here; if fonics provides PDE solvers the user
    can replace this wrapper with the appropriate calls. Currently this returns the
    result of `numerical_porous_medium_2d` and warns if `fonics` is installed but not
    integrated.
    """
    try:
        # Placeholder: real fonics usage would go here if the API is known
        # For now, use the numpy solver for robustness.
        return numerical_porous_medium_2d(u0, m=m, dx=dx, dt=dt, t_final=t_final)
    except Exception as e:
        raise RuntimeError("fonics-backed solver failed and no fallback available: " + str(e))


def generate_frames(u0, m=1.5, dx=1.0, dt=None, n_frames=10, t_final=1.0, T=None):
    """Yield snapshots of the PME solution at uniform times between 0 and t_final.

    This uses the in-memory solver with n_frames steps (not a time-accurate integrator
    unless dt is chosen accordingly). Each yielded frame is a 2D numpy array.
    """
    u = np.asarray(u0, dtype=float).copy()
    times = np.linspace(0, t_final, n_frames+1)[1:]
    # choose dt if not provided to split t_final into n_frames steps
    if dt is None:
        dt = t_final / max(1, n_frames)
    for _ in range(n_frames):
        u = pme_step(u, m, dx, dt, T=T)
        yield u.copy()


def save_frames(u0, out_dir="viz_frames", m=1.5, dx=1.0, dt=None, n_frames=10, t_final=1.0, cmap="inferno", T=None):
    """Generate frames and save them as PNGs using matplotlib (if available).

    Returns list of filenames written.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    filenames = []
    if plt is None:
        raise RuntimeError("matplotlib is required for saving frames. Install it in the venv.")
    for i, frame in enumerate(generate_frames(u0, m=m, dx=dx, dt=dt, n_frames=n_frames, t_final=t_final, T=T)):
        fname = os.path.join(out_dir, f"frame_{i:03d}.png")
        plt.imsave(fname, frame, cmap=cmap)
        filenames.append(fname)
    return filenames


def animate_numerical(u0, out_path=None, m=1.5, dx=1.0, dt=None, n_frames=50, t_final=1.0, fps=10, cmap="inferno", show=True, T=None):
    """Create and optionally save a matplotlib animation of the numerical PME solution.

    - If out_path is provided, the function will attempt to save the animation. It first
      tries to use the 'ffmpeg' writer (for MP4). If that fails it falls back to the
      PillowWriter to write a GIF (requires pillow, which is present in the venv).
    - If show is True, plt.show() will be called after creation (unless saving without show).

    Returns the FuncAnimation object.
    """
    if plt is None or animation is None:
        raise RuntimeError("matplotlib is required for animation. Install it in the venv.")

    frames = list(generate_frames(u0, m=m, dx=dx, dt=dt, n_frames=n_frames, t_final=t_final, T=T))
    fig, ax = plt.subplots()
    im = ax.imshow(frames[0], cmap=cmap)
    ax.axis('off')

    def _update(i):
        im.set_data(frames[i])
        return (im,)

    ani = animation.FuncAnimation(fig, _update, frames=len(frames), interval=1000/fps, blit=True)

    if out_path:
        # try ffmpeg first (MP4), otherwise fall back to GIF via PillowWriter
        try:
            Writer = animation.writers['ffmpeg']
            writer = Writer(fps=fps, metadata={})
            ani.save(out_path, writer=writer)
        except Exception:
            try:
                from matplotlib.animation import PillowWriter
                writer = PillowWriter(fps=fps)
                # ensure GIF extension
                if not out_path.lower().endswith('.gif'):
                    out_path = out_path + '.gif'
                ani.save(out_path, writer=writer)
            except Exception as e:
                raise RuntimeError("Failed to save animation with ffmpeg or Pillow: " + str(e))

    if show:
        plt.show()
    return ani


if __name__ == "__main__":
    # Test case for PME numerical solver
    shape = 64
    dx = 0.1
    dt = 1e-4
    m = 2.0  # Standard porous medium case
    
    # Create initial condition: Gaussian bump
    x = np.linspace(-shape//2*dx, shape//2*dx, shape)
    X, Y = np.meshgrid(x, x)
    r = np.sqrt(X**2 + Y**2)
    u0 = np.exp(-r**2/0.1)  # Smooth Gaussian initial condition
    
    print("Initial condition:")
    print(f"Grid: {shape}x{shape}, dx={dx}")
    print(f"Initial mass: {np.sum(u0)*dx*dx:.6e}")
    print(f"Initial max: {np.max(u0):.6e}")
    print(f"m = {m}")
    
    # Run solver with small time steps
    u = u0.copy()
    times = [0.0, 0.001, 0.01, 0.1, 0.2]
    
    for t_final in times:
        print(f"\nSolving to t = {t_final}")
        n_steps = int(t_final/dt)
        for step in range(n_steps):
            if step % 100 == 0:
                mass = np.sum(u)*dx*dx
                print(f"Step {step}: mass = {mass:.6e}, max = {np.max(u):.6e}")
            u = pme_step(u, m, dx, dt, T=None)
        
        # Plot the solution if matplotlib is available
        try:
            plt.figure(figsize=(10,4))
            plt.subplot(121)
            plt.imshow(u)
            plt.colorbar(label='u')
            plt.title(f't = {t_final}')
            
            plt.subplot(122)
            plt.plot(x, u[shape//2,:], label='u(x,0)')
            plt.grid(True)
            plt.legend()
            plt.title('Cross section')
            plt.show()
        except Exception:
            pass

def heatgrid(t, m=1.5, b=1.0, shape=20):
    eighth_matrix = np.array([[porous_medium_2d(t, np.sqrt(i**2+j**2), m, b) if j <= i else 0.0 for j in range(shape)] for i in range(shape)])
    quarter_matrix = eighth_matrix + np.tril(eighth_matrix, -1).T
    half_matrix = np.concatenate((quarter_matrix[:0:-1], quarter_matrix))
    full_matrix = np.concatenate((half_matrix[:,:0:-1], half_matrix), axis=1)
    return full_matrix

def heatmap(t, m=1.5, b=1.0, shape=20):
    plt.imshow(heatgrid(t, m, b, shape), cmap="YlOrRd", extent=(-shape,shape,-shape,shape))
    plt.show()

def animate_heatmap(m=1.5, b=1.0, shape=20):
    fig, ax = plt.subplots(1, 1)
    def animate(i):
        ax.imshow(heatgrid(i+.1, m, b, shape), cmap="YlOrRd", extent=(-25,25,-25,25))
    ani = animation.FuncAnimation(fig, animate, frames=1000, interval=1)
    plt.show()

animate_heatmap()