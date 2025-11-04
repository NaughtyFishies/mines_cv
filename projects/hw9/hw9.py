import numpy as np

Q = np.array([
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [1.5, 0.5, 0, 0],
    [0, 0, 1.5, 0.5],
    [2, 1, 0, 0],
    [0, 0, 2, 1],
    [2.5, 2, 0, 0],
    [0, 0, 2.5, 2]
])

b = np.array([
    [-0.9],
    [0.8],
    [-0.1],
    [1.3],
    [-0.4],
    [1.9],
    [-1.25],
    [2.55]
])

m, residuals, rank, s = np.linalg.lstsq(Q, b, rcond=None)
M = m.reshape(2, 2)

print("Transformation matrix M:\n", M)