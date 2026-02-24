import Needles
import numpy as np
import random

def scatter_coords(num_needles, wind, size_area):
    scatter_matrix = size_area*np.random.rand(num_needles, 4)
    return Needles.NeedleSystem(scatter_matrix, wind=wind)

def set_intersections(needle_system, epsilon):
    for i in range(1, len(needle_system.coord_matrix)):
        distances = np.linalg.norm(needle_system.coord_matrix[0:i] - needle_system.coord_matrix[i], axis=1)
        mask = distances < 1.0
        if np.any(mask):
            #TODO: improve this tremendously
            relevant_angles = []
            for j in np.argwhere(mask)[0]:
                intersect_coords = np.random.rand(2)
                needle_system.set_intersection(i, j, intersect_coords[0], intersect_coords[1])
                relevant_angles.append(needle_system.needle_list[j].angle)
            offset = [np.random.normal(relevant_angles[k], epsilon) for k in range(len(relevant_angles))]
            needle_system.needle_list[i].angle = np.sum(offset)

def set_smolder_points(needle_system, proportion_ignited):
    for i in range(len(needle_system.needle_list)):
        if random.random() < proportion_ignited:
            needle_system.needle_list[i].set_smolder_point(random.random())

def scatter(num_needles, wind=[0.0,0.0], size_area=10.0, epsilon=0.01, proportion_ignited=0.1):
    needle_system = scatter_coords(num_needles, wind, size_area)
    set_intersections(needle_system, epsilon)
    set_smolder_points(needle_system, proportion_ignited)
    return needle_system

if __name__ == "__main__":
    needle_system = scatter(200, size_area=10.0)
    Needles.simulate(needle_system)