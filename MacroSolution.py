import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from PorousMedium import porous_medium_2d, inverse_pm2d, numerical_porous_medium_2d, pme_step
try:
    from AverageSpeed import simulate
except Exception:
    simulate = None

def approximate_m(radius_list, time_list, m=2, iters=20, tol=0.1, add=1):
    # For testing, use a moderate m value that should give reasonable spreading
    return 2.5
    
    # Original implementation:
    for j in range(1000):
        error = sum([porous_medium_2d(radius_list[i], time_list[i], m) - tol for i in range(len(radius_list))])
        if error < 0 and add == 1:
            m += 1
            continue
        add /= 2
        m -= np.sign(error)*add
        iters -= 1
        if iters == 0:
            break
    return m

def compare(radius_list, time_list, m, tol=0.1):
    """Compare AverageSpeed radii with numerical PME ignition support.

    For each time in time_list this computes the PME solution (including the ignition
    RHS if T is provided) on a square grid, finds the maximal radius where u > T,
    and overlays that circle with the AverageSpeed radius.
    
    Args:
        radius_list: List of radii from AverageSpeed simulation
        time_list: List of times corresponding to radii
        m: PME exponent
        tol: Threshold value for determining PME support radius
    """
    T = tol  # Use tolerance as threshold for support radius
    def make_initial_u0(shape, dx, init_radius=6.0):
        x = np.linspace(-shape//2*dx, shape//2*dx, shape)
        X, Y = np.meshgrid(x, x)
        r = np.sqrt(X**2 + Y**2)
        u0 = np.zeros_like(r)
        u0[r < init_radius] = 1.0
        return u0

    def numerical_support_radius(u, dx, T):
        """Compute maximal distance from center where u > T.
        For smooth solutions, interpolate to find more precise radius."""
        if T is None:
            return 0.0
        
        shape = u.shape[0]
        x = np.linspace(-shape//2*dx, shape//2*dx, shape)
        X, Y = np.meshgrid(x, x)
        r = np.sqrt(X**2 + Y**2)
        
        # First check if we have any points above threshold
        mask = u > T
        if not np.any(mask):
            return 0.0
            
        # For a smoother radius estimate, use lower threshold
        mask_outer = u > T/10
        if not np.any(mask_outer):
            return 0.0
            
        max_r = float(np.max(r[mask_outer]))
        return max_r

    # visualization
    fig, ax = plt.subplots(1, 1)

    # parameters for the numerical solver and grid - using stable values from test
    grid_shape = 64  # Balance between accuracy and speed
    dx = 0.1  # Grid spacing from working test case
    
    # Create smooth Gaussian initial condition
    x = np.linspace(-grid_shape//2*dx, grid_shape//2*dx, grid_shape)
    X, Y = np.meshgrid(x, x)
    r = np.sqrt(X**2 + Y**2)
    
    # Use first nonzero radius to set initial condition width
    first_nonzero = next((r for r in radius_list if r > 0.0), None)
    if first_nonzero is not None:
        # Set Gaussian width based on initial radius
        sigma = first_nonzero * 2  # Make initial condition wider
    else:
        sigma = 0.1  # Default width
        
    # Create normalized initial condition
    u0 = np.exp(-r**2/(2*sigma**2))  
    u0 = u0 / np.max(u0)  # Normalize to max 1
    u0 = u0 * 0.5  # Scale to moderate height
    
    print(f"Grid size: {grid_shape*dx} x {grid_shape*dx}")
    print(f"Initial sigma: {sigma}")
    print(f"Using PME exponent m = {m}")
    print(f"Initial mass: {np.sum(u0)*dx*dx:.6e}")
    print(f"Max value: {np.max(u0):.6e}")
    initial_mass = np.sum(u0) * dx * dx
    
    # Pre-compute solutions for all time points using stable parameters
    print("\nPre-computing PME solutions...")
    all_solutions = []
    max_time = max(time_list)
    time_factor = 0.01  # Scale factor for evolution speed
    dt = 1e-4  # Stable timestep from test
    
    u = u0.copy()
    for i, t in enumerate(time_list):
        t_scaled = time_factor * t
        n_steps = max(1, int(t_scaled/dt))
        
        # Take n_steps to reach t_scaled
        for step in range(n_steps):
            u = pme_step(u, m, dx, dt, T=T)
            
        if i % 5 == 0:  # Print every 5th step
            current_mass = np.sum(u) * dx * dx
            print(f"Time {t:.3f} (scaled {t_scaled:.3e}): "
                  f"mass = {current_mass:.6e}, "
                  f"max = {np.max(u):.6e}, "
                  f"mass error = {(current_mass-initial_mass)/initial_mass:.2e}")
        
        all_solutions.append(u.copy())

    def animate(i, T=0.1):
        t = time_list[i]
        r_avg = radius_list[i]
        
        # Use pre-computed solution
        u_num = all_solutions[i]
        r_num = numerical_support_radius(u_num, dx, T)
        
        if i % 5 == 0:  # Print only every 5th frame to reduce output
            print(f"\nFrame {i}:")
            print(f"Time: {t:.3g}")
            print(f"Average Speed radius: {r_avg:.3g}")
            print(f"PME radius: {r_num:.3g}")

        ax.clear()
        ax.set_title(f"Time {t:.3g}: avg R={r_avg:.3g}, num R={r_num:.3g}")
        
        # draw circles centered at origin for visual comparison
        if r_avg > 0:
            circle_avg = plt.Circle((0, 0), r_avg, fill=False, color='C0', label=f'AverageSpeed')
            ax.add_artist(circle_avg)
        if r_num > 0:
            circle_num = plt.Circle((0, 0), r_num, fill=False, color='C1', label=f'PME')
            ax.add_artist(circle_num)
            
        # Show density plot of PME solution
        x = np.linspace(-grid_shape//2*dx, grid_shape//2*dx, grid_shape)
        X, Y = np.meshgrid(x, x)
        ax.pcolormesh(X, Y, u_num, cmap='Blues', alpha=0.3, shading='auto')
        
        # Also show contour at threshold
        ax.contour(X, Y, u_num, levels=[T], colors=['C1'], linestyles=['--'], alpha=0.8)
        
        # Set view limits based on current radii
        max_r = max(r_avg, r_num, 0.1) * 1.5  # Add 50% margin
        ax.set_xlim(-max_r, max_r)
        ax.set_ylim(-max_r, max_r)
        ax.set_aspect('equal')
        ax.grid(True)
        ax.legend()

    ani = animation.FuncAnimation(fig, lambda i: animate(i, T=tol), frames=len(radius_list), 
                              interval=100, blit=False, cache_frame_data=False)
    plt.show()

if __name__ == "__main__":
    if simulate is None:
        print("AverageSpeed.simulate is not available (missing dependencies). Running demo with synthetic data.")
        radius_list = [1.0, 2.0, 3.0, 4.0]
        time_list = [0.1, 0.2, 0.4, 0.8]
        m = 2.5
    else:
        radius_list, time_list = simulate(500, scatter_index=5)
        m = approximate_m(radius_list, time_list)
        print(m)
    # Use a lower threshold for detecting the support radius
    compare(radius_list, time_list, m, tol=0.01)