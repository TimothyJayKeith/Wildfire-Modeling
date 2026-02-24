import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import SmallestCircle as sc
from NeedleScatter import scatter_needles
from scipy.signal import savgol_filter

def area_rate_of_change_formula(t, radius_list, time_list):
    """Return the radial edge speed (dr/dt) interpolated at time t.

    This replaces the previous area-based measure. We compute a discrete
    derivative of radius w.r.t. time using numpy.gradient and then interpolate
    the speed at the requested time t.
    """
    # wrapper stays backward compatible but heavy work should be precomputed
    return area_rate_of_change_formula_cached(t, radius_list, time_list, None)


def compute_radial_speeds(radius_list, time_list, use_savgol=True, speed_smooth=True):
    """Compute smoothed radial speeds (dr/dt) once for the whole series.

    Steps:
    1. Optionally smooth the radius series with Savitzky-Golay (use_savgol).
    2. Compute dr/dt via numpy.gradient.
    3. Optionally smooth the speeds themselves (speed_smooth) with Savitzky-Golay.

    Returns (speeds, smooth_r) where speeds has the same length as radius_list.
    """
    r = np.asarray(radius_list, dtype=float)
    times = np.asarray(time_list, dtype=float)
    if len(r) == 0 or len(times) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    if len(r) == 1:
        return np.array([0.0], dtype=float), r
    smooth_r = r
    # smooth the radius series first (helps reduce noise amplification in derivative)
    if use_savgol and savgol_filter is not None and len(r) >= 5:
        win = min(9, len(r))
        if win % 2 == 0:
            win -= 1
        poly = min(3, win-1)
        try:
            smooth_r = savgol_filter(r, window_length=win, polyorder=poly)
        except Exception:
            smooth_r = r
    # compute derivative dr/dt
    speeds = np.gradient(smooth_r, times)
    # optionally smooth the speeds themselves to remove spikes
    if speed_smooth and savgol_filter is not None and len(speeds) >= 5:
        win_s = min(7, len(speeds))
        if win_s % 2 == 0:
            win_s -= 1
        poly_s = min(2, win_s-1)
        try:
            speeds = savgol_filter(speeds, window_length=win_s, polyorder=poly_s)
        except Exception:
            pass
    return speeds, smooth_r


def area_rate_of_change_formula_cached(t, radius_list, time_list, precomputed_speeds=None):
    """Compute/interpolate dr/dt at time t. If precomputed_speeds is provided, use it to avoid recomputation.

    Kept as a separate function so callers (like animate_circle) can compute speeds once and then pass them in.
    """
    times = np.asarray(time_list, dtype=float)
    if precomputed_speeds is None:
        speeds, _ = compute_radial_speeds(radius_list, time_list)
    else:
        speeds = np.asarray(precomputed_speeds, dtype=float)
    if speeds.size == 0:
        return 0.0
    return float(np.interp(t, times, speeds, left=speeds[0], right=speeds[-1]))
    
def simulate(num_needles, a=0.01, alpha=0.008, beta=0.055, wind=[0,0], scatter_index=2, tilt_index=.25, graph=False):
    b=lambda x, y: alpha*x + beta*y*(1-x**2)
    evol_list = scatter_needles(num_needles, a, b, wind, scatter_index, tilt_index)
    radius_list, time_list, circle_data, burn_data = sequential_smallest_circle(evol_list)
    if graph:
        x_coords = [point[0][0] for point in evol_list]
        y_coords = [point[0][1] for point in evol_list]
        animate_circle(radius_list, time_list, circle_data, burn_data, x_coords, y_coords)
    return radius_list, time_list

def sequential_smallest_circle(evol_list):
    r, c = sc.two_point_algorithm(evol_list[0][0], evol_list[1][0])
    radius_list = [r]
    time_list = [evol_list[1][1]]
    circle_data = [(r, c)]
    burn_data = [2]
    for i in range(2, len(evol_list)):
        if evol_list[i][1] == np.inf:
            break
        if not sc.in_circle(r, c, evol_list[i][0]):
            time_list.append(evol_list[i][1])
            r, c = sc.welzl([point[0] for point in evol_list[0:i+1]])
            circle_data.append((r, c))
            burn_data.append(i+1)
            radius_list.append(r)
    return radius_list, time_list, circle_data, burn_data
    
def animate_circle(radius_list, time_list, circle_data, burn_data, x_coords, y_coords, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=[10,5])
    plt.scatter(x_coords, y_coords)

    # precompute smoothed radial speeds once to avoid repeated savgol filtering
    t_arr = np.asarray(time_list, dtype=float)
    speeds, smooth_r = compute_radial_speeds(radius_list, time_list, use_savgol=True)
    if speeds.size == 0:
        speeds = np.array([0.0])

    def animate(i):
        T = np.arange(.01, time_list[i] + .01, .01)
        r = circle_data[i][0]
        c = circle_data[i][1]
        circle = plt.Circle(c, r, fill=False)
        ax1.clear()
        ax1.set_title("Visulization")
        ax1.scatter(x_coords[:burn_data[i]], y_coords[:burn_data[i]], c="red")
        ax1.scatter(x_coords[burn_data[i]:], y_coords[burn_data[i]:], c="goldenrod")
        ax1.add_artist(circle)
        ax1.set_xlim(c[0] - r - 1, c[0] + r + 1)
        ax1.set_ylim(c[1] - r - 1, c[1] + r + 1)
        ax1.set_aspect('equal')
        ax2.clear()
        # compute radial speed over T by interpolating the precomputed speeds
        radial_speeds = np.interp(T, t_arr, speeds, left=speeds[0], right=speeds[-1])
        ax2.set_title("Edge radial speed (dr/dt)")
        ymax = max(1e-6, np.max(speeds[:i+1]) if i < len(speeds) else np.max(speeds))
        ax2.set_ylim(0, 1.5 * ymax)
        ax2.plot(T, radial_speeds)

    ani = animation.FuncAnimation(fig, animate, frames=len(circle_data), interval=100)
    if save_path:
        ani.save(save_path, writer="pillow", fps=10)
    plt.show()


def compute_mean_edge_speed(radius_list, time_list, use_savgol=True, speed_smooth=True):
    """Return the mean radial edge speed (time-averaged) for a single simulation.

    This computes smoothed dr/dt and returns its mean over the available times.
    """
    speeds, _ = compute_radial_speeds(radius_list, time_list, use_savgol=use_savgol, speed_smooth=speed_smooth)
    if speeds.size == 0:
        return 0.0
    # ignore negative/zero times if any and take average of non-negative speeds
    return float(np.mean(speeds))


def _random_wind_vector(norm_min, norm_max):
    """Return a random 2D wind vector with magnitude uniformly sampled in [norm_min, norm_max]."""
    theta = np.random.uniform(0, 2*np.pi)
    r = np.random.uniform(norm_min, norm_max)
    return [r*np.cos(theta), r*np.sin(theta)]


def fit_beta_grid(beta_candidates, num_needles=200, a=0.01, alpha=0.008, n_repeats=3, wind_norm_range=(50,150), scatter_index=2, tilt_index=0.25, target_range=(0.2,5.0), graph=False):
    """Evaluate a grid of beta values and return summary metrics.

    For each beta in beta_candidates, runs `n_repeats` simulations with random wind
    vectors whose norms lie in `wind_norm_range`. Computes the mean radial edge speed
    for each run, then returns per-beta statistics: mean speed, std, and fraction of
    runs whose mean speed lies inside `target_range`.

    Returns a list of dicts with keys: beta, mean_speed, std_speed, frac_in_target, samples.
    Note: this can be expensive; reduce num_needles and n_repeats for quick tests.
    """
    results = []
    norm_min, norm_max = wind_norm_range
    for beta in beta_candidates:
        samples = []
        for _ in range(n_repeats):
            wind = _random_wind_vector(norm_min, norm_max)
            # build b function from alpha and beta
            b_fn = lambda x, y, alpha=alpha, beta=beta: alpha*x + beta*y*(1-x**2)
            try:
                radius_list, time_list = simulate(num_needles, a=a, alpha=alpha, beta=beta, wind=wind, scatter_index=scatter_index, tilt_index=tilt_index, graph=graph)
            except Exception as e:
                # simulation failed; record NaN and continue
                print(f"simulate failed for beta={beta}, wind={wind}: {e}")
                samples.append(np.nan)
                continue
            mean_speed = compute_mean_edge_speed(radius_list, time_list)
            samples.append(mean_speed)
        arr = np.asarray(samples, dtype=float)
        valid = arr[~np.isnan(arr)]
        mean_speed = float(np.nan) if valid.size == 0 else float(np.mean(valid))
        std_speed = float(np.nan) if valid.size == 0 else float(np.std(valid))
        frac_in_target = float(np.nan) if valid.size == 0 else float(np.mean((valid >= target_range[0]) & (valid <= target_range[1])))
        results.append({
            'beta': beta,
            'mean_speed': mean_speed,
            'std_speed': std_speed,
            'frac_in_target': frac_in_target,
            'samples': samples,
        })
    return results



if __name__ == "__main__":
    # print(fit_beta_grid([0.0548, 0.0549, 0.055, 0.0547, 0.0546], num_needles=200, n_repeats=5, graph=False))
    simulate(200, wind=[20,20], graph=True)