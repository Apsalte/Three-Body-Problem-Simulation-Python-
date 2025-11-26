import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ------------------------------
# Constants
# ------------------------------
G = 6.67430e-11  # gravitational constant

# Masses
m1 = 1.1e11
m2 = 1e11
m3 = 0.9e11

# Initial positions
x1, y1 = -1, 0
x2, y2 = 1, 0
x3, y3 = 0, 1.2

# Initial velocities
vx1, vy1 = 0.05, 0.1
vx2, vy2 = -0.05, -0.1
vx3, vy3 = 0.1, -0.05

initial_state = [x1, y1, x2, y2, x3, y3,
                 vx1, vy1, vx2, vy2, vx3, vy3]

# Time span
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 2000)  # fewer points for faster animation

# ------------------------------
# Derivatives function
# ------------------------------
def derivatives(t, state):
    x1, y1, x2, y2, x3, y3, vx1, vy1, vx2, vy2, vx3, vy3 = state

    r1 = np.array([x1, y1])
    r2 = np.array([x2, y2])
    r3 = np.array([x3, y3])

    r12 = r2 - r1
    r13 = r3 - r1
    r23 = r3 - r2

    d12 = np.linalg.norm(r12)
    d13 = np.linalg.norm(r13)
    d23 = np.linalg.norm(r23)

    a1 = G * (m2 * r12 / d12**3 + m3 * r13 / d13**3)
    a2 = G * (-m1 * r12 / d12**3 + m3 * r23 / d23**3)
    a3 = G * (-m1 * r13 / d13**3 - m2 * r23 / d23**3)

    return [vx1, vy1, vx2, vy2, vx3, vy3,
            a1[0], a1[1], a2[0], a2[1], a3[0], a3[1]]

# ------------------------------
# Solve ODE
# ------------------------------
sol = solve_ivp(derivatives, t_span, initial_state, t_eval=t_eval, rtol=1e-9, atol=1e-9)

x1_sol, y1_sol = sol.y[0], sol.y[1]
x2_sol, y2_sol = sol.y[2], sol.y[3]
x3_sol, y3_sol = sol.y[4], sol.y[5]

# ------------------------------
# Set up the figure for animation
# ------------------------------
fig, ax = plt.subplots(figsize=(8,8))
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Three-Body Problem Animation")
ax.grid(True)

# Plot points
body1, = ax.plot([], [], 'o', color='blue', markersize=8)
body2, = ax.plot([], [], 'o', color='orange', markersize=8)
body3, = ax.plot([], [], 'o', color='green', markersize=8)

# Trajectories
trail1, = ax.plot([], [], '-', color='blue', lw=1)
trail2, = ax.plot([], [], '-', color='orange', lw=1)
trail3, = ax.plot([], [], '-', color='green', lw=1)

# ------------------------------
# Animation function
# ------------------------------
def animate(i):
    body1.set_data(x1_sol[i], y1_sol[i])
    body2.set_data(x2_sol[i], y2_sol[i])
    body3.set_data(x3_sol[i], y3_sol[i])

    trail1.set_data(x1_sol[:i], y1_sol[:i])
    trail2.set_data(x2_sol[:i], y2_sol[:i])
    trail3.set_data(x3_sol[:i], y3_sol[:i])

    return body1, body2, body3, trail1, trail2, trail3

# ------------------------------
# Run animation
# ------------------------------
ani = FuncAnimation(fig, animate, frames=len(t_eval), interval=20, blit=True)
plt.show()
