import numpy as np
import os
import importlib
from scipy.optimize import brentq
from scipy.special import ellipk, ellipe
from sage.functions.jacobi import inverse_jacobi, jacobi

params_module = os.environ.get("PARAMS_MODULE")
params = importlib.import_module(params_module)
par = params.Params()

# ------------------ functions -------------------------

def H0_for_action_angle(q, p, par):
    Q = (q + np.pi) / par.lambd
    P = par.lambd * p
    return 0.5 * P**2 - par.A**2 * np.cos(par.lambd * Q)

def compute_action_angle(kappa_squared, P):
    K = ellipk(kappa_squared)
    E = ellipe(kappa_squared)

    # Canonical action
    action = 8 * par.A / (np.pi * par.lambd) * (
        E - (1 - kappa_squared) * K
    )

    # Physical angular frequency
    Omega = np.pi * par.omega_s / (2 * K)

    x = P / (2 * np.sqrt(kappa_squared) * par.A)
    u = inverse_jacobi('cn', float(x), float(kappa_squared))

    theta = (Omega / par.omega_s) * u

    return action, theta
    
def dV_dq(q, par): 
    return par.A**2 * np.sin(q) 

def Delta_q(p, psi, t, dt, par):
    return par.lambd**2 * p * dt + par.a * par.omega_m * np.cos(psi) * dt

def hamiltonian(q, p, par):
    H0 = 0.5 * par.lambd**2 * p**2 + par.A**2 * np.cos(q)    
    H1 = par.a * par.omega_m * np.cos(par.omega_m * par.t + par.phi_0) * p
    return H0 + H1

def compute_action_angle_inverse(X, Y):
    action = (X**2 + Y**2) / (2)
    theta = np.arctan2(-Y, X)
    return action, theta


def compute_Q_P(theta, Omega, kappa_squared):
    u = float(par.omega_s * theta / Omega)

    Q = (
        2 / par.lambd
        * np.arccos(jacobi('dn', u, float(kappa_squared)))
        * np.sign(np.sin(theta))
    )

    P = (
        2 * np.sqrt(kappa_squared) * par.A
        * jacobi('cn', u, float(kappa_squared))
    )

    return Q, P


def compute_phi_delta(Q, P):
    delta = P / par.lambd
    phi = par.lambd * Q - np.pi
    return phi, delta

def integrator_step(q, p, psi, t, dt, Delta_q, dV_dq, par):
    q += Delta_q(p, psi, t, dt/2, par)
    q = np.mod(q, 2 * np.pi)        
    t_mid = t + dt/2
    p += dt * dV_dq(q, par) - dt * 2 * par.damp_rate * p / par.beta**2 + np.sqrt(dt) * par.D * np.random.normal(0, 1, size=p.shape) 
    q += Delta_q(p, psi, t_mid, dt/2, par)
    q = np.mod(q, 2 * np.pi)     

    return q, p

def find_h0_numerical(I_target):
  # Estrai lo scalare se viene passato un array di dimensione 1
  if isinstance(I_target, np.ndarray):
    if I_target.size == 1:
      I_target = I_target.item()
    else:
      return np.array([find_h0_numerical(val) for val in I_target])

  def G_objective(h0_val):
    m = 0.5 * (1 + h0_val / par.A**2)
    epsilon = 1e-12
    m = np.clip(m, epsilon, 1 - epsilon)
    return (8 * par.A / (np.pi * par.lambd)) * (ellipe(m) - (1 - m) * ellipk(m)) - I_target

  epsilon_h = 1e-9 * par.A**2
  a = -par.A**2 + epsilon_h
  b = par.A**2 - epsilon_h

  I_min = (8 * par.A / (np.pi * par.lambd)) * (ellipe(1e-12) - (1 - 1e-12) * ellipk(1e-12))
  I_max = (8 * par.A / (np.pi * par.lambd)) * (
      ellipe(1 - 1e-12) - (1 - (1 - 1e-12)) * ellipk(1 - 1e-12)
  )

  if not (I_min <= I_target <= I_max):
    print(
        f'Attenzione: I_target={I_target} fuori range [{I_min}, {I_max}].'
        ' Salto la particella.'
    )
    return np.nan

  # Tenta la ricerca dello zero; se brentq fallisce per f(a)*f(b) > 0, restituisce NaN
  try:
    return brentq(G_objective, a, b)
  except ValueError:
    print(
      f'Attenzione: Impossibile trovare la radice per I_target={I_target}'
      ' (segno non discordante agli estremi). Salto la particella.'
    )
    return np.nan

def H_of_I(action, angle, q, p, kappa):
    q_term = np.exp(- np.pi * ellipk(1-kappa) / ellipk(kappa))
    G = 2 * np.pi * par.A / (par.lambd * ellipk(kappa)) * np.sqrt(q_term) / (1 + q_term)

    H0 = H0_for_action_angle(q, p, par)
    H1 = par.a * par.omega_m * G * np.cos(angle)
    term = action * par.omega_m

    return H0 + H1 - term

def birkhoff_average(phase_advances, n=1):
    N = len(phase_advances)
    k = np.arange(1, N)
    t = k/N
    weights = np.exp(-1/(t**n * (1-t)**n))
    weights[t <= 0] = 0
    weights[t >= 1] = 0
    norm = np.sum(weights)
    return np.sum(weights * phase_advances[1:]) / norm
