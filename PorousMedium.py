import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.linalg import solve_banded

class PorousMedium:
    def __init__(self, initial_data, time_step, space_step, diffusion_coefficient=1.0, wind_coefficient=0.015, wind=[0.0, 0.0], exponent=2.0, dampening_factor=0.01, ignition_exponent=10.0, forcing_coefficient=2.0):
        self.u = initial_data
        self.ht = time_step
        self.h = space_step
        self.d = diffusion_coefficient
        self.a = wind_coefficient
        self.w = wind
        self.b = exponent
        self.c = dampening_factor
        self.k = ignition_exponent
        self.f = lambda t: forcing_coefficient*np.exp(-1/(self.k*(t-1))) if t > 1 else 0.0  # Ignition function
    
    def compute_neumann_bc(self):
        # Boundary update using the same ghost-point discretization as ETCS,
        # but vectorized and applied only on the domain boundary.
        u_old = self.u
        u_new = u_old.copy()

        h2 = self.h**2
        u_pow = u_old**self.b
        f_vec = np.vectorize(self.f)

        # Top edge (i = 0), excluding corners.
        diffusion_top = self.d * (u_pow[0, 2:] + 2*u_pow[1, 1:-1] + u_pow[0, :-2] - 4*u_pow[0, 1:-1]) / h2
        wind_top = self.a * self.w[1] * (u_old[0, 2:] - u_old[0, :-2]) / (2*self.h)
        u_new[0, 1:-1] = u_old[0, 1:-1] + self.ht * (diffusion_top - wind_top - self.c*u_old[0, 1:-1] + f_vec(u_old[0, 1:-1]))

        # Bottom edge (i = -1), excluding corners.
        diffusion_bottom = self.d * (u_pow[-1, 2:] + 2*u_pow[-2, 1:-1] + u_pow[-1, :-2] - 4*u_pow[-1, 1:-1]) / h2
        wind_bottom = self.a * self.w[1] * (u_old[-1, 2:] - u_old[-1, :-2]) / (2*self.h)
        u_new[-1, 1:-1] = u_old[-1, 1:-1] + self.ht * (diffusion_bottom - wind_bottom - self.c*u_old[-1, 1:-1] + f_vec(u_old[-1, 1:-1]))

        # Left edge (j = 0), excluding corners.
        diffusion_left = self.d * (2*u_pow[1:-1, 1] + u_pow[2:, 0] + u_pow[:-2, 0] - 4*u_pow[1:-1, 0]) / h2
        wind_left = self.a * self.w[0] * (u_old[2:, 0] - u_old[:-2, 0]) / (2*self.h)
        u_new[1:-1, 0] = u_old[1:-1, 0] + self.ht * (diffusion_left - wind_left - self.c*u_old[1:-1, 0] + f_vec(u_old[1:-1, 0]))

        # Right edge (j = -1), excluding corners.
        diffusion_right = self.d * (2*u_pow[1:-1, -2] + u_pow[2:, -1] + u_pow[:-2, -1] - 4*u_pow[1:-1, -1]) / h2
        wind_right = self.a * self.w[0] * (u_old[2:, -1] - u_old[:-2, -1]) / (2*self.h)
        u_new[1:-1, -1] = u_old[1:-1, -1] + self.ht * (diffusion_right - wind_right - self.c*u_old[1:-1, -1] + f_vec(u_old[1:-1, -1]))

        # Corners.
        corner_diff = 2*self.d/h2
        u_new[0, 0] = u_old[0, 0] + self.ht * (corner_diff*(u_pow[0, 1] + u_pow[1, 0] - 2*u_pow[0, 0]) - self.c*u_old[0, 0] + self.f(u_old[0, 0]))
        u_new[0, -1] = u_old[0, -1] + self.ht * (corner_diff*(u_pow[0, -2] + u_pow[1, -1] - 2*u_pow[0, -1]) - self.c*u_old[0, -1] + self.f(u_old[0, -1]))
        u_new[-1, 0] = u_old[-1, 0] + self.ht * (corner_diff*(u_pow[-1, 1] + u_pow[-2, 0] - 2*u_pow[-1, 0]) - self.c*u_old[-1, 0] + self.f(u_old[-1, 0]))
        u_new[-1, -1] = u_old[-1, -1] + self.ht * (corner_diff*(u_pow[-1, -2] + u_pow[-2, -1] - 2*u_pow[-1, -1]) - self.c*u_old[-1, -1] + self.f(u_old[-1, -1]))

        # Write boundary updates back; keep interior unchanged.
        self.u[0, :] = u_new[0, :]
        self.u[-1, :] = u_new[-1, :]
        self.u[1:-1, 0] = u_new[1:-1, 0]
        self.u[1:-1, -1] = u_new[1:-1, -1]

    def ETCS_step(self):
        # Enforce homogeneous Neumann boundary conditions (zero normal derivative)

        u_new = np.copy(self.u)
        n_i = len(self.u)
        n_j = len(self.u[0])
        # Boundaries handled by Neumann conditions using the ghost point method
        for i in range(n_i):
            for j in range(n_j):
                if i == 0 and j == 0:
                    diffusion_term = 2*self.d * (self.u[i,j+1]**self.b + self.u[i+1,j]**self.b - 2*self.u[i,j]**self.b) / self.h**2
                    wind_term = 0  # No wind contribution at the corner
                elif i == 0 and j == len(self.u[0]) - 1:
                    diffusion_term = 2*self.d * (self.u[i,j-1]**self.b + self.u[i+1,j]**self.b - 2*self.u[i,j]**self.b) / self.h**2
                    wind_term = 0  # No wind contribution at the corner
                elif i == len(self.u) - 1 and j == 0:
                    diffusion_term = 2*self.d * (self.u[i,j+1]**self.b + self.u[i-1,j]**self.b - 2*self.u[i,j]**self.b) / self.h**2
                    wind_term = 0  # No wind contribution at the corner
                elif i == len(self.u) - 1 and j == len(self.u[0]) - 1:
                    diffusion_term = 2*self.d * (self.u[i,j-1]**self.b + self.u[i-1,j]**self.b - 2*self.u[i,j]**self.b) / self.h**2
                    wind_term = 0  # No wind contribution at the corner
                elif i == 0:
                    diffusion_term = self.d * (self.u[i,j+1]**self.b + 2*self.u[i+1,j]**self.b + self.u[i,j-1]**self.b - 4*self.u[i,j]**self.b) / self.h**2
                    wind_term = self.a * self.w[1]*(self.u[i,j+1] - self.u[i,j-1]) / (2 * self.h)
                elif i == len(self.u) - 1:
                    diffusion_term = self.d * (self.u[i,j+1]**self.b + 2*self.u[i-1,j]**self.b + self.u[i,j-1]**self.b - 4*self.u[i,j]**self.b) / self.h**2
                    wind_term = self.a * self.w[1]*(self.u[i,j+1] - self.u[i,j-1]) / (2 * self.h)
                elif j == 0:
                    diffusion_term = self.d * (2*self.u[i,j+1]**self.b + self.u[i+1,j]**self.b + self.u[i-1,j]**self.b - 4*self.u[i,j]**self.b) / self.h**2
                    wind_term = self.a * self.w[0]*(self.u[i+1,j] - self.u[i-1,j]) / (2 * self.h)
                elif j == len(self.u[0]) - 1:
                    diffusion_term = self.d * (2*self.u[i,j-1]**self.b + self.u[i+1,j]**self.b + self.u[i-1,j]**self.b - 4*self.u[i,j]**self.b) / self.h**2
                    wind_term = self.a * self.w[0]*(self.u[i+1,j] - self.u[i-1,j]) / (2 * self.h)
                else:
                    diffusion_term = self.d * (self.u[i,j+1]**self.b + self.u[i,j-1]**self.b + self.u[i+1,j]**self.b + self.u[i-1,j]**self.b - 4*self.u[i,j]**self.b) / self.h**2
                    wind_term = self.a * (self.w[0]*(self.u[i+1,j] - self.u[i-1,j]) + self.w[1]*(self.u[i,j+1] - self.u[i,j-1])) / (2 * self.h)
                u_new[i, j] += self.ht * (diffusion_term - wind_term - self.c * self.u[i, j] + self.f(self.ht))

        # # Apply Neumann BCs to the new solution by copying adjacent interior values
        # u_new[0, :] = u_new[1, :]
        # u_new[-1, :] = u_new[-2, :]
        # u_new[:, 0] = u_new[:, 1]
        # u_new[:, -1] = u_new[:, -2]

        return u_new
    
    def run_ETCS_simulation(self, steps, visualize=False, save_path=None):
        if visualize:
            frames = []
        for i in range(steps):
            self.u = self.ETCS_step()
            if visualize:
                frames.append(self.u.copy())
        if visualize:
            self.animate_heatmap(frames, save_path=save_path)
        return self.u
    
    def ADI_explicit(self, axis, index):
        if axis == 0:  # x-direction
            explicit = np.zeros(len(self.u)-2)
            j = index
            for ii in range(len(self.u)-2):
                i = ii + 1
                D = self.d*self.b*self.u[i, index]**(self.b - 1)
                if ii == 0:
                    # Row for i=1: move a*u_0 to RHS -> RHS -= a*u_0
                    a = -(self.w[0]*self.ht)/(2*self.h) - D*self.ht/(self.h**2)
                    boundary_term = -a * self.u[i-1, j]
                elif ii == len(self.u)-3:
                    # Row for i=N-2: move c*u_{N-1} to RHS -> RHS -= c*u_{N-1}
                    c = (self.w[0]*self.ht)/(2*self.h) - D*self.ht/(self.h**2)
                    boundary_term = -c * self.u[i+1, j]
                else:
                    boundary_term = 0
                diffusion_term = self.d * (self.u[i,j+1]**self.b + self.u[i,j-1]**self.b - 2*self.u[i,j]**self.b) / self.h**2
                wind_term = self.a * self.w[1]*(self.u[i,j+1] - self.u[i,j-1]) / (2 * self.h)
                explicit[ii] = 2*self.u[i, j] + self.ht * (diffusion_term - wind_term - self.c * self.u[i, j]/2 + self.f(self.u[i,j])/2) + boundary_term
        elif axis == 1:  # y-direction
            explicit = np.zeros(len(self.u[0])-2)
            i = index
            for jj in range(len(self.u[0])-2):
                j = jj + 1
                D = self.d*self.b*self.u[i, j]**(self.b - 1)
                if jj == 0:
                    a = -(self.w[1]*self.ht)/(2*self.h) - D*self.ht/(self.h**2)
                    boundary_term = -a * self.u[i, j-1]
                elif jj == len(self.u[0])-3:
                    c = (self.w[1]*self.ht)/(2*self.h) - D*self.ht/(self.h**2)
                    boundary_term = -c * self.u[i, j+1]
                else:
                    boundary_term = 0
                diffusion_term = self.d * (self.u[i+1,j]**self.b + self.u[i-1,j]**self.b - 2*self.u[i,j]**self.b) / self.h**2
                wind_term = self.a * self.w[0]*(self.u[i+1,j] - self.u[i-1,j]) / (2 * self.h)
                explicit[jj] = 2*self.u[i, j] + self.ht * (diffusion_term - wind_term - self.c * self.u[i, j]/2 + self.f(self.u[i,j])/2) + boundary_term
        return explicit
    
    def ADI_matrix(self, axis, index, updated_u=None):
        if updated_u is None:
            updated_u = self.u
        if axis == 0:  # x-direction
            n = len(self.u) - 2
            matrix = np.zeros((n, n))
            for ii in range(n):
                i = ii + 1
                D = self.d*self.b*updated_u[i, index]**(self.b - 1)
                df = self.f(updated_u[i, index])/(self.k*(updated_u[i, index]-1))**2 if updated_u[i, index] > 1 else 0.0  # Avoid division by zero
                matrix[ii, ii] = 2 + 2*D*self.ht/(self.h**2) + self.c*self.ht/2 - df*self.ht/2
                if ii > 0:
                    matrix[ii, ii-1] = -(self.w[0]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
                if ii < n-1:
                    matrix[ii, ii+1] = (self.w[0]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
        elif axis == 1:  # y-direction
            n = len(self.u[0]) - 2
            matrix = np.zeros((n, n))
            for jj in range(n):
                j = jj + 1
                D = self.d*self.b*updated_u[index, j]**(self.b - 1)
                df = self.f(updated_u[index, j])/(self.k*(updated_u[index, j]-1))**2 if updated_u[index, j] > 1 else 0.0  # Avoid division by zero
                matrix[jj, jj] = 2 + 2*D*self.ht/(self.h**2) + self.c*self.ht/2 - df*self.ht/2
                if jj > 0:
                    matrix[jj, jj-1] = -(self.w[1]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
                if jj < n-1:
                    matrix[jj, jj+1] = (self.w[1]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
        return matrix

    def ADI_matrix_banded(self, axis, index, updated_u=None):
        if updated_u is None:
            updated_u = self.u
        if axis == 0:  # x-direction
            n = len(self.u) - 2
            ab = np.zeros((3, n))
            for ii in range(n):
                i = ii + 1
                D = self.d*self.b*updated_u[i, index]**(self.b - 1)
                df = self.f(updated_u[i, index])/(self.k*(updated_u[i, index]-1))**2 if updated_u[i, index] > 1 else 0.0
                ab[1, ii] = 2 + 2*D*self.ht/(self.h**2) + self.c*self.ht/2 - df*self.ht/2
                if ii > 0:
                    ab[2, ii-1] = -(self.w[0]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
                if ii < n-1:
                    ab[0, ii+1] = (self.w[0]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
        elif axis == 1:  # y-direction
            n = len(self.u[0]) - 2
            ab = np.zeros((3, n))
            for jj in range(n):
                j = jj + 1
                D = self.d*self.b*updated_u[index, j]**(self.b - 1)
                df = self.f(updated_u[index, j])/(self.k*(updated_u[index, j]-1))**2 if updated_u[index, j] > 1 else 0.0
                ab[1, jj] = 2 + 2*D*self.ht/(self.h**2) + self.c*self.ht/2 - df*self.ht/2
                if jj > 0:
                    ab[2, jj-1] = -(self.w[1]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
                if jj < n-1:
                    ab[0, jj+1] = (self.w[1]*self.ht)/(2*self.h)-D*self.ht/(self.h**2)
        return ab
    
    def ADI_step(self):
        self.compute_neumann_bc()  # Ensure Neumann BCs are applied before the ADI step
        for j in range(1, len(self.u[0])-1): # Implicit in x-direction, explicit in y-direction
            explicit = self.ADI_explicit(0, j)
            ab = self.ADI_matrix_banded(0, j)
            # Solve tridiagonal banded system with one lower and one upper diagonal.
            u_new = solve_banded((1, 1), ab, explicit)
            # Update the solution along the specified axis
            self.u[1:len(self.u)-1, j] = u_new
        for i in range(1, len(self.u)-1): # Implicit in y-direction, explicit in x-direction
            explicit = self.ADI_explicit(1, i)
            ab = self.ADI_matrix_banded(1, i)
            # Solve tridiagonal banded system with one lower and one upper diagonal.
            u_new = solve_banded((1, 1), ab, explicit)
            # Update the solution along the specified axis
            self.u[i, 1:len(self.u[0])-1] = u_new
    
    def run_ADI_simulation(self, steps, visualize=False, save_path=None):
        if visualize:
            frames = []
        for i in range(steps):
            self.ADI_step()
            if visualize:
                frames.append(self.u.copy())
        if visualize:
            self.animate_heatmap(frames, save_path=save_path)
        return self.u
    
    def animate_heatmap(self, frames, save_path=None):
        fig, ax = plt.subplots()
        def animate(i):
            ax.clear()
            # Use Cartesian-style orientation: origin at lower-left.
            ax.imshow(frames[i], cmap='hot', interpolation='nearest', origin='lower')
            ax.set_title(f'Time Step: {i}')
        ani = animation.FuncAnimation(fig, animate, frames=len(frames), interval=50, blit=False)
        plt.colorbar(ax.imshow(frames[0], cmap='hot', interpolation='nearest', origin='lower'), ax=ax)  # Add colorbar for reference
        if save_path:
            ani.save(save_path, writer='pillow')
        plt.show()
        return ani
# Example usage
if __name__ == "__main__":
    grid_size = 100
    initial_data = np.ones((grid_size, grid_size))*0.5  # Initial condition
    initial_data[grid_size//2-1:grid_size//2+2, grid_size//2-1:grid_size//2+2] = 1.5  # Points of higher concentration in the center
    porous_medium = PorousMedium(initial_data, time_step=0.1, space_step=2.0, wind=[1.0,1.0], ignition_exponent=15.0, forcing_coefficient=2.0, dampening_factor=0.02, exponent=2.0)
    porous_medium.run_ADI_simulation(steps=200, visualize=True)
    print(max(porous_medium.u.flatten()))