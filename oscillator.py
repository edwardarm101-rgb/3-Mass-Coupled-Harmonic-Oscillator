#Imports
import numpy as np
import matplotlib.pyplot as plt

#Define variables of mass and spring constant
m1, m2, m3 = 1, 2, 2.5
k1w, k12, k23, k3w = 2.0208, 1.9604, 2.3911, 2.1377

#Define matrices of mass & spring constant
M = np.diag([m1, m2, m3])
K = np.array([[(k1w+k12), -k12, 0],
              [-k12, (k12+k23), -k23],
              [0, -k23, (k23+k3w)]])

#Calculate matrix M_inv * K
mat = np.linalg.solve(M, K)

#Calculate the eigenvalues & eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(mat)

#Sort from lowest fq to highest fq
idx = np.argsort(np.real(eigenvalues))
eigenvalues = eigenvalues[idx]
eigenvectors = np.real(eigenvectors[:, idx])
omegas = np.real(np.sqrt(eigenvalues))

#Plotting
t = np.linspace(0, 15, 500)
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

for i, ax in enumerate(axes):
    omega = omegas[i]
    mode_shape = eigenvectors[:, i]
    x1 = mode_shape[0] * np.cos(omega * t)
    x2 = mode_shape[1] * np.cos(omega * t)
    x3 = mode_shape[2] * np.cos(omega * t)

    ax.plot(t, x1, label='Mass 1')
    ax.plot(t, x2, label='Mass 2')
    ax.plot(t, x3, label='Mass 3')
    ax.set_title(f'Normal Mode {i + 1} (Frequency: {np.round(omega, 5)} rad/s)')
    ax.set_ylabel('Displacement')
    ax.grid(True, alpha=0.4)
    ax.legend(loc='upper right')

axes[-1].set_xlabel('Time (s)')
plt.tight_layout()
plt.show()


