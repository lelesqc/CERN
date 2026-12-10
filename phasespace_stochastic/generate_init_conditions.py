import os
import importlib
import sys
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.special import ellipk
from pathlib import Path

import functions as fn

params_module = os.environ.get("PARAMS_MODULE")
params = importlib.import_module(params_module)
par = params.Params()

config = os.environ.get("CONFIG")

def generate_grid_big(grid_lim, n_particles):
  X = np.linspace(-0.01, grid_lim, n_particles)
  Y = np.zeros_like(X)

  action, theta = fn.compute_action_angle_inverse(X, Y)

  Q_list = []
  P_list = []

  for act, angle in zip(action, theta):
    act_scalar = act.item() if isinstance(act, np.ndarray) else act

    h_0 = fn.find_h0_numerical(act_scalar)

    if np.isnan(h_0):
      continue

    kappa_squared = 0.5 * (1 + h_0 / (par.A**2))
    freq = np.pi * par.omega_s / (2 * ellipk(kappa_squared))

    Q, P = fn.compute_Q_P(angle, freq, kappa_squared)

    Q_list.append(Q)
    P_list.append(P)

  Q_arr = np.array(Q_list)
  P_arr = np.array(P_list)

  phi, delta = fn.compute_phi_delta(Q_arr, P_arr)
  phi = np.mod(phi, 2 * np.pi)

  q_init = phi
  p_init = delta

  return q_init, p_init

def generate_grid(grid_lim, n_particles):
    X = np.linspace(-0.001, grid_lim, n_particles)
    Y = 0

    action, theta = fn.compute_action_angle_inverse(X, Y)

    kappa_squared_list = np.zeros(len(action))
    Omega_list = np.zeros(len(action))
    Q_list = np.zeros(len(action))
    P_list = np.zeros(len(action))

    for i, act in enumerate(action):
        h_0 = fn.find_h0_numerical(act)
        kappa_squared = 0.5 * (1 + h_0 / (par.A**2))
        kappa_squared_list[i] = kappa_squared
        Omega_list[i] = np.pi * par.omega_s / (2 * ellipk(kappa_squared))

    for i, (angle, freq, k2) in enumerate(zip(theta, Omega_list, kappa_squared_list)):
        Q, P = fn.compute_Q_P(angle, freq, k2)
        Q_list[i] = Q
        P_list[i] = P

    Q = Q_list
    P = P_list 

    phi, delta = fn.compute_phi_delta(Q, P)
    phi = np.mod(phi, 2 * np.pi) 
    q_init = phi
    p_init = delta

    return q_init, p_init

def generate_circle(radius, n_particles):
    X_list = np.empty(n_particles)
    Y_list = np.empty(n_particles)
    kappa_squared_list = np.empty(n_particles)
    Omega_list = np.empty(n_particles)
    Q_list = np.empty(n_particles)
    P_list = np.empty(n_particles)

    count = 0

    while count < n_particles:
        X = random.uniform(-radius, radius)
        Y = random.uniform(-radius, radius)

        if X**2 + Y**2 <= radius**2:
            X_list[count] = X
            Y_list[count] = Y
            count += 1

    action, theta = fn.compute_action_angle_inverse(X_list, Y_list)

    for i, act in enumerate(action):
        h_0 = fn.find_h0_numerical(act)
        kappa_squared = 0.5 * (1 + h_0 / (par.A**2))
        if np.any(kappa_squared > 1):
            print("kappa2 > 1")
        kappa_squared_list[i] = kappa_squared
        Omega_list[i] = np.pi / 2 * (par.A / ellipk(kappa_squared))

    for i, (angle, freq, k2) in enumerate(zip(theta, Omega_list, kappa_squared_list)):
        Q, P = fn.compute_Q_P(angle, freq, k2)
        Q_list[i] = Q
        P_list[i] = P

    phi, delta = fn.compute_phi_delta(Q_list, P_list)
    phi = np.mod(phi, 2 * np.pi) 
    q_init = np.array(phi)
    p_init = np.array(delta)

    return q_init, p_init



def generate_pencil_beam(n_particles, X_center, Y_center=0):

    # Maximum action for unperturbed librations
    I_sep = 8 * par.A / (np.pi * par.lambd)

    # Ideal pencil beam: all particles at the same point
    X = np.full(n_particles, X_center, dtype=float)
    Y = np.full(n_particles, Y_center, dtype=float)

    # Canonical action-angle coordinates
    I, theta = fn.compute_action_angle_inverse(
        X_center, Y_center
    )

    if not (0 < I < I_sep):
        raise ValueError(
            f"Initial action I={I:.6e} "
            f"outside libration domain (0, {I_sep:.6e})"
        )

    # Invert action to obtain unperturbed energy
    h0 = fn.find_h0_numerical(I)

    if not np.isfinite(h0):
        raise ValueError("Invalid initial action")

    k2 = 0.5 * (1 + h0 / par.A**2)

    # Physical synchrotron frequency at this action
    Omega = np.pi * par.omega_s / (2 * ellipk(k2))

    # Inverse action-angle transformation
    Q, P = fn.compute_Q_P(theta, Omega, k2)

    # Physical coordinates
    phi, delta = fn.compute_phi_delta(Q, P)

    # Identical initial conditions for all particles
    q_init = np.full(n_particles, float(phi), dtype=float)
    p_init = np.full(n_particles, float(delta), dtype=float)

    q_init = np.mod(q_init, 2 * np.pi)

    """phasespace = np.load(f"action_angle/phasespace_75_a{par.a:.7f}_nu{par.omega_m/par.omega_s:.5f}_{machine}_{config}.npz")
    x_ps = phasespace["x"]
    y_ps = phasespace["y"]

    plt.scatter(x_ps, y_ps, s=1)
    plt.scatter(X, Y, s=10)
    plt.show()"""

    return q_init, p_init

def generate_gaussian(n_particles):
    X_list = []
    Y_list = []
    action_list = []
    theta_list = []

    freq = "nu_0.850"

    x_center = 0
    y_center = 0

    if machine=="fcc":
        config_name="ww"
        base_dir = f"./final_data_otherconfig/{config_name}/{freq}"
        npz_path = os.path.join(base_dir, f"isl_eps_0.0650.npz")
    else:
        config_name="als"
        base_dir = f"./final_data_otherconfig/{config_name}/{freq}"
        npz_path = os.path.join(base_dir, f"isl_eps_0.0400.npz")
    
    data = np.load(npz_path)    

    x = data["x"]
    y = data["y"]  

    if x.ndim == 1:
        x0 = np.mean(x)
        y0 = np.mean(y)
        X = np.vstack([x - x0, y - y0])  # shape (2, N)
    elif x.ndim == 2:
        x0 = np.mean(x[-1, :])
        y0 = np.mean(y[-1, :])
        X = np.vstack([x[-1, :] - x0, y[-1, :] - y0])  # shape (2, N)
    
    Sigma = np.cov(X)  # (2, 2)
    det_Sigma = np.linalg.det(Sigma)
    emittance = np.sqrt(det_Sigma)

    target_emit = 2.5 * emittance

    std_dev = np.sqrt(target_emit)
    r_cut = 3.5 * std_dev

    while len(X_list) < n_particles:
        X_try = np.random.normal(loc=x_center, scale=std_dev, size=n_particles)
        Y_try = np.random.normal(loc=y_center, scale=std_dev, size=n_particles)
        #r=x_max
        mask = (X_try - x_center)**2 + (Y_try - y_center)**2 <= r_cut**2
        X_try = X_try[mask]
        Y_try = Y_try[mask]

        if config == "als":
            X_try += 6
        elif config == "z":
            X_try += 2 
        else:
            X_try += 4
        Y_try -= 1

        action_try, theta_try = fn.compute_action_angle_inverse(X_try, Y_try)

        for X, Y, act, theta in zip(X_try, Y_try, action_try, theta_try):
            try:
                h_0 = fn.find_h0_numerical(act)
            except ValueError:
                continue
            X_list.append(X)
            Y_list.append(Y)
            action_list.append(act)
            theta_list.append(theta)
            if len(X_list) >= n_particles:
                break

    X_list = np.array(X_list[:n_particles])
    Y_list = np.array(Y_list[:n_particles])
    action = np.array(action_list[:n_particles])
    theta = np.array(theta_list[:n_particles])

    kappa_squared_list = np.empty(n_particles)
    Omega_list = np.empty(n_particles)
    Q_list = np.empty(n_particles)
    P_list = np.empty(n_particles)

    for i, act in enumerate(action):
        h_0 = fn.find_h0_numerical(act)
        kappa_squared = 0.5 * (1 + h_0 / (par.A**2))
        kappa_squared_list[i] = kappa_squared
        Omega_list[i] = np.pi / 2 * (par.A / ellipk(kappa_squared))

    for i, (angle, freq, k2) in enumerate(zip(theta, Omega_list, kappa_squared_list)):
        Q, P = fn.compute_Q_P(angle, freq, k2)
        Q_list[i] = Q
        P_list[i] = P

    phi, delta = fn.compute_phi_delta(Q_list, P_list)
    phi = np.mod(phi, 2 * np.pi) 
    q_init = np.array(phi)
    p_init = np.array(delta)
    
    """phasespace = np.load(f"action_angle/phasespace_75_a{par.a:.7f}_nu{par.omega_m/par.omega_s:.5f}_{machine}_{config}.npz")
    x_ps = phasespace["x"]
    y_ps = phasespace["y"]

    plt.scatter(x_ps, y_ps, s=1)
    plt.scatter(X_list, Y_list, s=1)
    plt.show()"""

    return q_init, p_init

def load_data_qp(filename):
    data = np.load(filename)
    q = data['q']
    p = data['p']

    q_init = np.array(q)
    p_init = np.array(p)

    return q_init, p_init

def load_data_xy(filename):
    data = np.load(filename)
    x = data['x_out']
    y = data['y_out']

    x = x[0]
    y = y[0]

    action, theta = fn.compute_action_angle_inverse(x, y)

    kappa_squared_list = np.zeros(len(action))
    Omega_list = np.zeros(len(action))
    Q_list = np.zeros(len(action))
    P_list = np.zeros(len(action))

    for i, act in enumerate(action):
        h_0 = fn.find_h0_numerical(act)
        kappa_squared = 0.5 * (1 + h_0 / (par.A**2))
        kappa_squared_list[i] = kappa_squared
        Omega_list[i] = np.pi / 2 * (par.A / ellipk(kappa_squared))

    for i, (angle, freq, k2) in enumerate(zip(theta, Omega_list, kappa_squared_list)):
        Q, P = fn.compute_Q_P(angle, freq, k2)
        Q_list[i] = Q
        P_list[i] = P

    Q = Q_list
    P = P_list 

    phi, delta = fn.compute_phi_delta(Q, P)
    phi = np.mod(phi, 2 * np.pi) 
    q_init = phi
    p_init = delta

    return q_init, p_init

# ---------------------------------------


if __name__ == "__main__":
    machine = os.environ.get("MACHINE").lower()
    
    init_type = sys.argv[1]
    grid_lim = float(sys.argv[2])
    n_particles = int(sys.argv[3])
    loaded_data = sys.argv[4] if len(sys.argv) > 5 else None   

    seed = int(os.environ.get("SEED", "12345"))
    np.random.seed(seed)

    if loaded_data is not None:
        #q_init, p_init = load_data_xy(loaded_data)
        q_init, p_init = load_data_qp(loaded_data)

    elif init_type == "gaussian":
        q_init, p_init = generate_gaussian(n_particles)
    elif init_type == "circle":
        q_init, p_init = generate_circle(grid_lim, n_particles)
    elif init_type == "grid":
        q_init, p_init = generate_grid(grid_lim, n_particles)
    elif init_type == "grid_big":
        q_init, p_init = generate_grid_big(grid_lim, n_particles)
    elif init_type == "pencil":
        X_center = float(os.environ["PENCIL_X"])
        Y_center = float(os.environ.get("PENCIL_Y", "0"))

        q_init, p_init = generate_pencil_beam(n_particles, X_center, Y_center)
    
    output_dir = "init_conditions"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    file_path = os.path.join(output_dir, f"init_qp_{n_particles}_{init_type}_{machine}.npz")
    np.savez(file_path, q=q_init, p=p_init)