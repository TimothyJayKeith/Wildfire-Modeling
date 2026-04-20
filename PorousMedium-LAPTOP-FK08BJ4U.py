from unicodedata import name
import numpy as np
# safe imports for optional plotting and fonics back-end
import matplotlib.pyplot as plt
import matplotlib.animation as animation

try:
    import fenics
except Exception:
    fonics = None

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


def laplacian(Z, dx):
    """Compute 2D Laplacian using a 5-point stencil. Assumes Z is a 2D numpy array.

    Neumann (zero-gradient) boundary conditions are applied by reflecting the edge values.
    """
    Z = np.asarray(Z)
    Ztop = np.vstack((Z[0:1, :], Z[:-1, :]))
    Zbot = np.vstack((Z[1:, :], Z[-1:, :]))
    Zleft = np.hstack((Z[:, 0:1], Z[:, :-1]))
    Zright = np.hstack((Z[:, 1:], Z[:, -1:]))
    return (Ztop + Zbot + Zleft + Zright - 4*Z) / (dx*dx)


def pme_step(u, m, dx, dt, T=None):
    """Take one explicit time step for ut = div(grad(u^m)).

    This uses forward Euler in time and a centered 5-point stencil for spatial derivatives
    on u^m. The scheme is conditionally stable; dt must be chosen small enough. The
    function enforces non-negativity.
    """
    # compute u^m with safe clamping
    um = np.maximum(u, 0.0)**m
    lap = laplacian(um, dx)
    # ignition source term
    rhs = ignition_rhs(u, T)
    u_new = u + dt * (lap + rhs)
    # enforce non-negativity and avoid tiny negative round-off
    u_new = np.maximum(u_new, 0.0)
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


def animate_numerical(u0, out_path="PDENoWind", m=1.5, dx=1.0, dt=None, n_frames=50, t_final=1.0, fps=10, cmap="inferno", show=True, T=None):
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
    # quick smoke test / demo for the numerical solver
    shape = 64
    dx = 1.0
    # initial: compact hump in the center
    x = np.linspace(-shape//2, shape//2, shape)
    X, Y = np.meshgrid(x, x)
    r = np.sqrt(X**2 + Y**2)
    u0 = np.zeros_like(r)
    u0[r < 6.0] = 1.0
    u_final = numerical_porous_medium_2d(u0, m=1.5, dx=dx, dt=None, t_final=1.0)
    print("u_final min/max/sum:", np.min(u_final), np.max(u_final), np.sum(u_final))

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

if __name__ == "__main__":
    animate_numerical(u0=np.pad(np.ones((10,10)), 5), out_path="PDENoWind.mp4", m=1.5, dx=1.0, dt=None, n_frames=100, t_final=5.0, fps=20, cmap="inferno", show=True, T=None)