import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

def positive(x):
    if x >= 0:
        return x
    return np.inf

def scatter_needles(num_needles, a=0.01, b = lambda x, y: 0.008*x + 0.1*y*(1-x**2), wind=[0.0, 0.0], scatter_index=2, tilt_index=.25):
    wind = np.array(wind)
    evol_list = [(np.array([0.0, 0.0]), 0.0)]
    for i in range(num_needles):
        num_inters = 0
        while num_inters == 0:
            num_inters = poisson.rvs(scatter_index)
        h_direc = 2*np.random.rand(1, 2)[0] - 1
        h_direc = h_direc/np.linalg.norm(h_direc)
        v_direc = np.random.normal(1.0, tilt_index) % 2 - 1
        # scalar_inter_locations = np.random.normal(0.0, 1/4, num_inters)
        scalar_inter_locations = (np.random.rand(num_inters) - .5)
        vector_inter_locations = [loc*h_direc*(1-np.abs(v_direc)) + evol_list[i][0] for loc in scalar_inter_locations]
        w = np.dot(wind, h_direc)
        times_hit = [positive(x/(np.sign(x)*a + b(v_direc, w))) + evol_list[i][1] for x in scalar_inter_locations]
        evol_list += [(vector_inter_locations[j], times_hit[j]) for j in range(len(vector_inter_locations))]
        evol_list.sort(key=lambda x: x[1])
    return evol_list

if __name__ == "__main__":
    evol_list = scatter_needles(10000, wind=[20,20])
    plt.scatter([point[0][0] for point in evol_list], [point[0][1] for point in evol_list])
    plt.show()