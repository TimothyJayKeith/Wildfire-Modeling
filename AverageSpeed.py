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
    
def simulate(num_needles, a=0.01, alpha=0.008, beta=0.01, wind=[0,0], scatter_index=2, tilt_index=.25, graph=False, save_animation_path=None):
    b=lambda x, y: alpha*x + beta*y*(1-x**2)
    evol_list = scatter_needles(num_needles, a, b, wind, scatter_index, tilt_index)
    radius_list, time_list, circle_data, burn_data = sequential_smallest_circle(evol_list)
    
    # Check if we generated enough circle data
    if len(circle_data) < 5:
        raise ValueError(f"Insufficient circle data: only {len(circle_data)} entries (minimum 5 required)")
    
    speeds, smooth_r = compute_radial_speeds(radius_list, time_list, use_savgol=True)
    
    # Check if mean speed is negative (non-physical)
    mean_speed_check = np.mean(speeds)
    if mean_speed_check < 0:
        raise ValueError(f"Non-physical negative average speed: {mean_speed_check:.6f}")
    
    if graph:
        x_coords = [point[0][0] for point in evol_list]
        y_coords = [point[0][1] for point in evol_list]
        animate_circle(radius_list, time_list, circle_data, burn_data, speeds, x_coords, y_coords, save_path=save_animation_path)
    return np.mean(speeds)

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
    
def animate_circle(radius_list, time_list, circle_data, burn_data, speeds, x_coords, y_coords, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=[10,5])
    plt.scatter(x_coords, y_coords)

    # precompute smoothed radial speeds once to avoid repeated savgol filtering
    t_arr = np.asarray(time_list, dtype=float)
    if speeds.size == 0:
        speeds = np.array([0.0])

    # determine fixed bounds for the visualization subplot (ax1)
    pad = 0.25
    x_min = min(x_coords) if len(x_coords) > 0 else 0.0
    x_max = max(x_coords) if len(x_coords) > 0 else 0.0
    y_min = min(y_coords) if len(y_coords) > 0 else 0.0
    y_max = max(y_coords) if len(y_coords) > 0 else 0.0
    # include all circle extents as well
    for (r, c) in circle_data:
        x_min = min(x_min, c[0] - r - pad)
        x_max = max(x_max, c[0] + r + pad)
        y_min = min(y_min, c[1] - r - pad)
        y_max = max(y_max, c[1] + r + pad)

    # determine fixed bounds for the radial-speed subplot (ax2)
    t_max = max(time_list) if len(time_list) > 0 else 0.0
    y_speed_max = max(1e-6, np.max(speeds))

    # initialize axes with fixed limits
    ax1.set_xlim(x_min - pad, x_max + pad)
    ax1.set_ylim(y_min - pad, y_max + pad)
    ax1.set_title("Visulization")
    ax1.set_aspect('equal')
    ax2.set_xlim(0, t_max + 0.01)
    ax2.set_ylim(0, 1.5 * y_speed_max)
    ax2.set_title("Edge radial speed (dr/dt)")

    def animate(i):
        T = np.arange(.01, time_list[i] + .01, .01)
        r = circle_data[i][0]
        c = circle_data[i][1]
        circle = plt.Circle(c, r, fill=False)
        ax1.clear()
        ax1.set_title("Visulization")
        ax1.scatter(x_coords[burn_data[i]:], y_coords[burn_data[i]:], c="goldenrod")
        ax1.scatter(x_coords[:burn_data[i]], y_coords[:burn_data[i]], c="red")
        ax1.add_artist(circle)
        # reapply fixed limits after clearing
        ax1.set_xlim(x_min - pad, x_max + pad)
        ax1.set_ylim(y_min - pad, y_max + pad)
        ax1.set_aspect('equal')
        ax2.clear()
        # compute radial speed over T by interpolating the precomputed speeds
        radial_speeds = np.interp(T, t_arr, speeds, left=speeds[0], right=speeds[-1])
        ax2.set_title("Edge radial speed (dr/dt)")
        # reapply fixed limits for the speed plot
        ax2.set_xlim(0, t_max + 0.01)
        ax2.set_ylim(0, 1.5 * y_speed_max)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Radial speed (cm/s)")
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


def _target_speed_for_wind(wind_norm, wind_norm_range, target_range):
    """Map wind magnitude to a target speed inside target_range.

    Low wind maps toward the lower end of target_range and high wind maps toward
    the upper end, with linear interpolation for intermediate winds.
    """
    norm_min, norm_max = wind_norm_range
    low, high = target_range
    if np.isclose(norm_min, norm_max):
        return float(0.5 * (low + high))
    w = (wind_norm - norm_min) / (norm_max - norm_min)
    w = float(np.clip(w, 0.0, 1.0))
    return float(low + w * (high - low))


def _proximity_score(speed, target, target_range):
    """Return a [0, 1] score based on distance to target speed.

    1.0 means perfect match to target, 0.0 means at least one full target-range
    width away from target.
    """
    span = float(target_range[1] - target_range[0])
    if span <= 0:
        return float(np.nan)
    score = 1.0 - (abs(speed - target) / span)
    return float(np.clip(score, 0.0, 1.0))


def fit_beta_grid(beta_candidates, num_needles=200, a=0.01, alpha=0.008, n_repeats=3, wind_norm_range=(50,150), scatter_index=2, tilt_index=0.25, target_range=(0.2,5.0), graph=False):
    """Evaluate a grid of beta values and return summary metrics.

    For each beta in beta_candidates, runs `n_repeats` simulations with random wind
    vectors whose norms lie in `wind_norm_range`. Computes the mean radial edge speed
    for each run, then returns per-beta statistics: mean speed, std, fraction of
    runs whose mean speed lies inside `target_range`, and a wind-aware proximity
    score. The proximity score rewards closeness to a wind-dependent target speed:
    low wind prefers the lower edge of target_range, high wind prefers the upper
    edge, and intermediate winds interpolate linearly.

    Returns a list of dicts with keys: beta, mean_speed, std_speed, frac_in_target,
    mean_proximity_score, samples.
    Note: this can be expensive; reduce num_needles and n_repeats for quick tests.
    """
    results = []
    norm_min, norm_max = wind_norm_range
    for beta in beta_candidates:
        samples = []
        proximity_scores = []
        for _ in range(n_repeats):
            wind = _random_wind_vector(norm_min, norm_max)
            wind_norm = float(np.linalg.norm(wind))
            try:
                mean_speed = simulate(num_needles, a=a, alpha=alpha, beta=beta, wind=wind, scatter_index=scatter_index, tilt_index=tilt_index, graph=graph)
            except Exception as e:
                # simulation failed; record NaN and continue
                print(f"simulate failed for beta={beta}, wind={wind}: {e}")
                samples.append(np.nan)
                proximity_scores.append(np.nan)
                continue
            samples.append(mean_speed)
            target_speed = _target_speed_for_wind(wind_norm, wind_norm_range, target_range)
            proximity_scores.append(_proximity_score(mean_speed, target_speed, target_range))
        arr = np.asarray(samples, dtype=float)
        score_arr = np.asarray(proximity_scores, dtype=float)
        valid = arr[~np.isnan(arr)]
        valid_scores = score_arr[~np.isnan(score_arr)]
        mean_speed = float(np.nan) if valid.size == 0 else float(np.mean(valid))
        std_speed = float(np.nan) if valid.size == 0 else float(np.std(valid))
        frac_in_target = float(np.nan) if valid.size == 0 else float(np.mean((valid >= target_range[0]) & (valid <= target_range[1])))
        mean_proximity_score = float(np.nan) if valid_scores.size == 0 else float(np.mean(valid_scores))
        results.append({
            'beta': beta,
            'mean_speed': mean_speed,
            'std_speed': std_speed,
            'frac_in_target': frac_in_target,
            'mean_proximity_score': mean_proximity_score,
            'samples': samples,
        })
    
    # Print summary
    print("\n" + "="*50)
    print("BETA GRID RESULTS")
    print("="*50)
    print(f"{'Beta':<12} {'Frac in Target':<15} {'Proximity':<12}")
    print("-"*50)
    for result in results:
        print(f"{result['beta']:<12.6f} {result['frac_in_target']:<15.4f} {result['mean_proximity_score']:<12.4f}")
    print("="*50 + "\n")
    
    return results


def parameter_sweep(num_needles_range=(50, 500, 75), scatter_range=(0.25, 5, 0.5), tilt_range=(0.1, 0.4, 0.05), 
                    a=0.01, alpha=0.008, beta=0.025, wind=[0, 0]):
    """Perform a parameter sweep over number of needles, scatter index, and tilt index.
    
    Args:
        num_needles_range: (min, max, step) tuple for number of needles
        scatter_range: (min, max, step) tuple for scatter index
        tilt_range: (min, max, step) tuple for tilt index
        a, alpha, beta, wind: fixed simulation parameters
    
    Returns:
        List of dicts with keys: num_needles, scatter_index, tilt_index, mean_speed
    """
    # Generate parameter ranges
    num_needles_vals = np.arange(num_needles_range[0], num_needles_range[1] + num_needles_range[2], num_needles_range[2], dtype=int)
    scatter_vals = np.arange(scatter_range[0], scatter_range[1] + scatter_range[2], scatter_range[2])
    tilt_vals = np.arange(tilt_range[0], tilt_range[1] + tilt_range[2], tilt_range[2])
    
    results = []
    total_runs = len(num_needles_vals) * len(scatter_vals) * len(tilt_vals)
    run_count = 0
    
    for num_needles in num_needles_vals:
        for scatter_idx in scatter_vals:
            for tilt_idx in tilt_vals:
                run_count += 1
                try:
                    mean_speed = simulate(num_needles, a=a, alpha=alpha, beta=beta, wind=wind, 
                                        scatter_index=scatter_idx, tilt_index=tilt_idx, graph=False)
                    results.append({
                        'num_needles': num_needles,
                        'scatter_index': scatter_idx,
                        'tilt_index': tilt_idx,
                        'mean_speed': mean_speed,
                    })
                    print(f"[{run_count}/{total_runs}] needles={num_needles}, scatter={scatter_idx:.2f}, tilt={tilt_idx:.2f}: speed={mean_speed:.6f}")
                except Exception as e:
                    print(f"[{run_count}/{total_runs}] needles={num_needles}, scatter={scatter_idx:.2f}, tilt={tilt_idx:.2f}: FAILED - {e}")
                    results.append({
                        'num_needles': num_needles,
                        'scatter_index': scatter_idx,
                        'tilt_index': tilt_idx,
                        'mean_speed': np.nan,
                    })
    
    # Print summary statistics
    print("\n" + "="*80)
    print("PARAMETER SWEEP SUMMARY")
    print("="*80)
    
    # Create summary output string
    summary_lines = []
    summary_lines.append("\n" + "="*80)
    summary_lines.append("PARAMETER SWEEP SUMMARY")
    summary_lines.append("="*80)
    
    # Overall statistics
    speeds_array = np.array([r['mean_speed'] for r in results if not np.isnan(r['mean_speed'])])
    print(f"\nOverall Statistics:")
    summary_lines.append(f"\nOverall Statistics:")
    print(f"  Total simulations: {len(results)}")
    summary_lines.append(f"  Total simulations: {len(results)}")
    print(f"  Successful runs: {len(speeds_array)}")
    summary_lines.append(f"  Successful runs: {len(speeds_array)}")
    print(f"  Mean speed: {np.mean(speeds_array):.6f}")
    summary_lines.append(f"  Mean speed: {np.mean(speeds_array):.6f}")
    print(f"  Std dev: {np.std(speeds_array):.6f}")
    summary_lines.append(f"  Std dev: {np.std(speeds_array):.6f}")
    print(f"  Min speed: {np.min(speeds_array):.6f}")
    summary_lines.append(f"  Min speed: {np.min(speeds_array):.6f}")
    print(f"  Max speed: {np.max(speeds_array):.6f}")
    summary_lines.append(f"  Max speed: {np.max(speeds_array):.6f}")
    
    # Effect of number of needles
    print(f"\nEffect of Number of Needles:")
    summary_lines.append(f"\nEffect of Number of Needles:")
    for nn in num_needles_vals:
        nn_speeds = np.array([r['mean_speed'] for r in results if r['num_needles'] == nn and not np.isnan(r['mean_speed'])])
        if len(nn_speeds) > 0:
            line = f"  {nn} needles: mean={np.mean(nn_speeds):.6f}, std={np.std(nn_speeds):.6f}"
            print(line)
            summary_lines.append(line)
    
    # Effect of scatter index
    print(f"\nEffect of Scatter Index:")
    summary_lines.append(f"\nEffect of Scatter Index:")
    for si in sorted(scatter_vals):
        si_speeds = np.array([r['mean_speed'] for r in results if r['scatter_index'] == si and not np.isnan(r['mean_speed'])])
        if len(si_speeds) > 0:
            line = f"  Scatter {si:.2f}: mean={np.mean(si_speeds):.6f}, std={np.std(si_speeds):.6f}"
            print(line)
            summary_lines.append(line)
    
    # Effect of tilt index
    print(f"\nEffect of Tilt Index:")
    summary_lines.append(f"\nEffect of Tilt Index:")
    for ti in sorted(tilt_vals):
        ti_speeds = np.array([r['mean_speed'] for r in results if r['tilt_index'] == ti and not np.isnan(r['mean_speed'])])
        if len(ti_speeds) > 0:
            line = f"  Tilt {ti:.2f}: mean={np.mean(ti_speeds):.6f}, std={np.std(ti_speeds):.6f}"
            print(line)
            summary_lines.append(line)
    
    # Correlation analysis
    print(f"\nCorrelation with Speed:")
    summary_lines.append(f"\nCorrelation with Speed:")
    needles_vals = np.array([r['num_needles'] for r in results if not np.isnan(r['mean_speed'])])
    scatter_vals_corr = np.array([r['scatter_index'] for r in results if not np.isnan(r['mean_speed'])])
    tilt_vals_corr = np.array([r['tilt_index'] for r in results if not np.isnan(r['mean_speed'])])
    speeds_for_corr = np.array([r['mean_speed'] for r in results if not np.isnan(r['mean_speed'])])
    
    corr_needles = np.corrcoef(needles_vals, speeds_for_corr)[0, 1]
    corr_scatter = np.corrcoef(scatter_vals_corr, speeds_for_corr)[0, 1]
    corr_tilt = np.corrcoef(tilt_vals_corr, speeds_for_corr)[0, 1]
    
    line = f"  Number of needles: r={corr_needles:.4f}"
    print(line)
    summary_lines.append(line)
    line = f"  Scatter index: r={corr_scatter:.4f}"
    print(line)
    summary_lines.append(line)
    line = f"  Tilt index: r={corr_tilt:.4f}"
    print(line)
    summary_lines.append(line)
    print("="*80)
    summary_lines.append("="*80)
    
    # Write summary to file
    with open("parameter_sweep_results.txt", "w") as f:
        f.write("\n".join(summary_lines))
    
    return results


def parameter_sweep_with_wind(wind_norm_range=(20, 200, 20), num_needles_range=(100, 400, 75), scatter_range=(0.5, 3, 0.5), tilt_range=(0.15, 0.35, 0.05),
                               a=0.01, alpha=0.008, beta=0.025):
    """Perform a parameter sweep including wind norm along with other parameters.
    
    Args:
        wind_norm_range: (min, max, step) tuple for wind norm magnitude
        num_needles_range: (min, max, step) tuple for number of needles
        scatter_range: (min, max, step) tuple for scatter index
        tilt_range: (min, max, step) tuple for tilt index
        a, alpha, beta: fixed simulation parameters
    
    Returns:
        List of dicts with keys: wind_norm, num_needles, scatter_index, tilt_index, mean_speed
    """
    # Generate parameter ranges
    wind_norm_vals = np.arange(wind_norm_range[0], wind_norm_range[1] + wind_norm_range[2], wind_norm_range[2])
    num_needles_vals = np.arange(num_needles_range[0], num_needles_range[1] + num_needles_range[2], num_needles_range[2], dtype=int)
    scatter_vals = np.arange(scatter_range[0], scatter_range[1] + scatter_range[2], scatter_range[2])
    tilt_vals = np.arange(tilt_range[0], tilt_range[1] + tilt_range[2], tilt_range[2])
    
    results = []
    total_runs = len(wind_norm_vals) * len(num_needles_vals) * len(scatter_vals) * len(tilt_vals)
    run_count = 0
    
    for wind_norm in wind_norm_vals:
        for num_needles in num_needles_vals:
            for scatter_idx in scatter_vals:
                for tilt_idx in tilt_vals:
                    run_count += 1
                    # Generate random wind vector with specified norm
                    wind = _random_wind_vector(wind_norm, wind_norm)
                    try:
                        mean_speed = simulate(num_needles, a=a, alpha=alpha, beta=beta, wind=wind, 
                                            scatter_index=scatter_idx, tilt_index=tilt_idx, graph=False)
                        results.append({
                            'wind_norm': wind_norm,
                            'num_needles': num_needles,
                            'scatter_index': scatter_idx,
                            'tilt_index': tilt_idx,
                            'mean_speed': mean_speed,
                        })
                        print(f"[{run_count}/{total_runs}] wind={wind_norm:.1f}, needles={num_needles}, scatter={scatter_idx:.2f}, tilt={tilt_idx:.2f}: speed={mean_speed:.6f}")
                    except Exception as e:
                        print(f"[{run_count}/{total_runs}] wind={wind_norm:.1f}, needles={num_needles}, scatter={scatter_idx:.2f}, tilt={tilt_idx:.2f}: FAILED - {e}")
                        results.append({
                            'wind_norm': wind_norm,
                            'num_needles': num_needles,
                            'scatter_index': scatter_idx,
                            'tilt_index': tilt_idx,
                            'mean_speed': np.nan,
                        })
    
    # Print summary statistics
    print("\n" + "="*80)
    print("PARAMETER SWEEP WITH WIND - SUMMARY")
    print("="*80)
    
    # Create summary output string
    summary_lines = []
    summary_lines.append("\n" + "="*80)
    summary_lines.append("PARAMETER SWEEP WITH WIND - SUMMARY")
    summary_lines.append("="*80)
    
    # Overall statistics
    speeds_array = np.array([r['mean_speed'] for r in results if not np.isnan(r['mean_speed'])])
    print(f"\nOverall Statistics:")
    summary_lines.append(f"\nOverall Statistics:")
    print(f"  Total simulations: {len(results)}")
    summary_lines.append(f"  Total simulations: {len(results)}")
    print(f"  Successful runs: {len(speeds_array)}")
    summary_lines.append(f"  Successful runs: {len(speeds_array)}")
    print(f"  Mean speed: {np.mean(speeds_array):.6f}")
    summary_lines.append(f"  Mean speed: {np.mean(speeds_array):.6f}")
    print(f"  Std dev: {np.std(speeds_array):.6f}")
    summary_lines.append(f"  Std dev: {np.std(speeds_array):.6f}")
    print(f"  Min speed: {np.min(speeds_array):.6f}")
    summary_lines.append(f"  Min speed: {np.min(speeds_array):.6f}")
    print(f"  Max speed: {np.max(speeds_array):.6f}")
    summary_lines.append(f"  Max speed: {np.max(speeds_array):.6f}")
    
    # Effect of wind norm
    print(f"\nEffect of Wind Norm:")
    summary_lines.append(f"\nEffect of Wind Norm:")
    for wn in wind_norm_vals:
        wn_speeds = np.array([r['mean_speed'] for r in results if r['wind_norm'] == wn and not np.isnan(r['mean_speed'])])
        if len(wn_speeds) > 0:
            line = f"  Wind norm {wn:.1f}: mean={np.mean(wn_speeds):.6f}, std={np.std(wn_speeds):.6f}"
            print(line)
            summary_lines.append(line)
    
    # Effect of number of needles
    print(f"\nEffect of Number of Needles:")
    summary_lines.append(f"\nEffect of Number of Needles:")
    for nn in num_needles_vals:
        nn_speeds = np.array([r['mean_speed'] for r in results if r['num_needles'] == nn and not np.isnan(r['mean_speed'])])
        if len(nn_speeds) > 0:
            line = f"  {nn} needles: mean={np.mean(nn_speeds):.6f}, std={np.std(nn_speeds):.6f}"
            print(line)
            summary_lines.append(line)
    
    # Effect of scatter index
    print(f"\nEffect of Scatter Index:")
    summary_lines.append(f"\nEffect of Scatter Index:")
    for si in sorted(scatter_vals):
        si_speeds = np.array([r['mean_speed'] for r in results if r['scatter_index'] == si and not np.isnan(r['mean_speed'])])
        if len(si_speeds) > 0:
            line = f"  Scatter {si:.2f}: mean={np.mean(si_speeds):.6f}, std={np.std(si_speeds):.6f}"
            print(line)
            summary_lines.append(line)
    
    # Effect of tilt index
    print(f"\nEffect of Tilt Index:")
    summary_lines.append(f"\nEffect of Tilt Index:")
    for ti in sorted(tilt_vals):
        ti_speeds = np.array([r['mean_speed'] for r in results if r['tilt_index'] == ti and not np.isnan(r['mean_speed'])])
        if len(ti_speeds) > 0:
            line = f"  Tilt {ti:.2f}: mean={np.mean(ti_speeds):.6f}, std={np.std(ti_speeds):.6f}"
            print(line)
            summary_lines.append(line)
    
    # Correlation analysis
    print(f"\nCorrelation with Speed:")
    summary_lines.append(f"\nCorrelation with Speed:")
    wind_vals = np.array([r['wind_norm'] for r in results if not np.isnan(r['mean_speed'])])
    needles_vals = np.array([r['num_needles'] for r in results if not np.isnan(r['mean_speed'])])
    scatter_vals_corr = np.array([r['scatter_index'] for r in results if not np.isnan(r['mean_speed'])])
    tilt_vals_corr = np.array([r['tilt_index'] for r in results if not np.isnan(r['mean_speed'])])
    speeds_for_corr = np.array([r['mean_speed'] for r in results if not np.isnan(r['mean_speed'])])
    
    corr_wind = np.corrcoef(wind_vals, speeds_for_corr)[0, 1]
    corr_needles = np.corrcoef(needles_vals, speeds_for_corr)[0, 1]
    corr_scatter = np.corrcoef(scatter_vals_corr, speeds_for_corr)[0, 1]
    corr_tilt = np.corrcoef(tilt_vals_corr, speeds_for_corr)[0, 1]
    
    line = f"  Wind norm: r={corr_wind:.4f}"
    print(line)
    summary_lines.append(line)
    line = f"  Number of needles: r={corr_needles:.4f}"
    print(line)
    summary_lines.append(line)
    line = f"  Scatter index: r={corr_scatter:.4f}"
    print(line)
    summary_lines.append(line)
    line = f"  Tilt index: r={corr_tilt:.4f}"
    print(line)
    summary_lines.append(line)
    print("="*80)
    summary_lines.append("="*80)
    
    # Write summary to file
    with open("parameter_sweep_with_wind_results.txt", "w") as f:
        f.write("\n".join(summary_lines))
    
    return results



if __name__ == "__main__":
    # fit_beta_grid([0.005, 0.0075, 0.01, 0.0125, 0.015], num_needles=200, n_repeats=20, graph=False)
    # parameter_sweep()
    parameter_sweep_with_wind(beta=0.01)
    # print(simulate(200, a=0.01, alpha=0.008, beta=0.025, wind=[20, 20], scatter_index=2, tilt_index=0.25, graph=True, save_animation_path="SomeWind.gif"))