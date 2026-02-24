import numpy as np
import matplotlib.pyplot as plt
import random

def two_point_algorithm(p1, p2):
    d = (p1 - p2)/2
    r = np.linalg.norm(d)
    c = p2 + d
    return r, c

def three_point_algorithm(p1, p2, p3):
    try:
        coeffs = 2*(p1 - np.stack((p2, p3)))
        b = np.dot(p1, p1) - np.array([np.dot(p2, p2), np.dot(p3, p3)])
        c = np.linalg.solve(coeffs, b)
        r = np.linalg.norm(p1 - c)
    except np.linalg.LinAlgError:
        new_p1, new_p2 = find_end_points([p1, p2, p3])
        r, c = two_point_algorithm(new_p1, new_p2)
    return r, c

def find_end_points(point_list):
    new_p1 = min(point_list, key = lambda x: x[0])
    new_p2 = max(point_list, key = lambda x: x[0])
    if np.allclose(new_p1, new_p2):
        new_p1 = min(point_list, key = lambda x: x[1])
        new_p2 = max(point_list, key = lambda x: x[1])
    return new_p1, new_p2

def in_circle(r, c, p):
    d2 = np.dot(c - p, c - p)
    r_square = r**2
    return d2 <= r_square or np.isclose(d2, r_square)
    # return np.linalg.norm(c - p) <= r

def area(r):
    return np.pi * r**2

def an2cross(v1, v2, v3):
    return (v2[0] - v1[0]) * (v3[1] - v1[1]) - (v2[1] - v1[1]) * (v3[0] - v1[0])

def welzl(points):
    p = points[-1]
    shuffled = points[0:-1]
    random.shuffle(shuffled)
    r, c = two_point_algorithm(p, shuffled[0])
    for i in range(1, len(shuffled)):
        if in_circle(r, c, shuffled[i]):
            continue
        left = None
        right = None
        q = shuffled[i]
        r, c = two_point_algorithm(p, q)
        for j in range(i):
            if in_circle(r, c, shuffled[j]):
                continue
            s = shuffled[j]
            v = an2cross(p, q, s)
            temp_r, temp_c = three_point_algorithm(p, q, s)
            if v > 0.0 and (left is None or an2cross(p, q, temp_c) > an2cross(p, q, left[1])):
                left = temp_r, temp_c
            if v < 0.0 and (right is None or an2cross(p, q, temp_c) < an2cross(p, q, right[1])):
                right = temp_r, temp_c
    
        if left is None and right is None:
            continue
        elif right is None:
            r, c = left
        elif left is None or right[0] <= left[0]:
            r, c = right
        else:
            r, c = left
    return r, c

def graph(r, c, points=None):
    fig, ax = plt.subplots()
    circle = plt.Circle(c, r, fill=False)
    ax.add_artist(circle)
    if points is not None:
        plt.scatter([point[0] for point in points], [point[1] for point in points])
    ax.set_xlim(c[0] - r - 1, c[0] + r + 1)
    ax.set_ylim(c[1] - r - 1, c[1] + r + 1)
    ax.scale = 1.0
    plt.show()

if __name__ == "__main__":
    points = np.random.rand(10, 2)
    r, c = welzl(points)
    graph(r, c, points)