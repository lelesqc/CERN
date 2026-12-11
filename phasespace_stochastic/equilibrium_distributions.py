#%%
import os
import importlib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from tempfile import TemporaryDirectory
from scipy.special import ellipk, ellipe, ellipj, ellipkinc
from scipy.optimize import brentq, root
from tqdm.auto import tqdm


config = "ww"            # "z", "ww", "als"

nu_m = 0.85
epsilon = 0.0503

file_path = Path(
    f"./new_attempts/{config}/nu_{nu_m:.3f}/"
    f"isl_eps_{epsilon:.4f}.npz"
)

max_particles = 2000     # None to use all particles
seed = 42

psi_0 = 0.0
n_turns = 2000
n_substeps = 200
n_bins = 50

output_dir = Path("./equilibrium_distributions") / config
output_dir.mkdir(parents=True, exist_ok=True)

tag = f"nu_{nu_m:.5f}_eps_{epsilon:.7f}"

plot_title = (
    rf"{config.upper()}, "
    rf"$\nu_\mathrm{{m}}={nu_m}$, "
    rf"$a\nu_\mathrm{{m}}={epsilon}$"
)


# ============================================================
# Machine parameters
# ============================================================

os.environ["MACHINE"] = "ALS" if config == "als" else "FCC"
os.environ["CONFIG"] = config
os.environ["THERMAL_BATH"] = "no"
os.environ["MODULATION"] = "yes"

params_module = (
    "params_als" if config == "als"
    else f"params_fcc_{config}"
)

params = importlib.import_module(params_module)

with TemporaryDirectory() as tmp_dir:

    yaml_path = Path(tmp_dir) / "params.yaml"

    yaml_path.write_text(
        f"epsilon: {epsilon:.17g}\n"
        f"nu_m: {nu_m:.17g}\n"
    )

    par = params.Params(config_path=str(yaml_path))

omega_m = nu_m * par.omega_s
a = epsilon / nu_m


# ============================================================
# Load stochastic equilibrium
# ============================================================

with np.load(file_path) as data:
    X = np.asarray(data["x"], dtype=float)
    Y = np.asarray(data["y"], dtype=float)

if X.ndim > 1:
    X, Y = X[-1], Y[-1]

mask = np.isfinite(X) & np.isfinite(Y)
X, Y = X[mask], Y[mask]

rng = np.random.default_rng(seed)

if max_particles is not None and len(X) > max_particles:

    indices = rng.choice(
        len(X), max_particles, replace=False
    )

    X, Y = X[indices], Y[indices]


# ============================================================
# Action-angle transformations
# ============================================================

def action_from_k2(k2):

    return (
        8 * par.A / (np.pi * par.lambd)
        * (ellipe(k2) - (1 - k2) * ellipk(k2))
    )


def wrap_angle(angle):

    return (angle + np.pi) % (2 * np.pi) - np.pi


I = (X**2 + Y**2) / 2
theta = np.arctan2(-Y, X)

k2_max = 1 - 1e-12

mask = (I >= 0) & (I < action_from_k2(k2_max))

X, Y = X[mask], Y[mask]
I, theta = I[mask], theta[mask]

if len(I) == 0:
    raise RuntimeError("No valid initial conditions.")

k2 = np.array([
    brentq(
        lambda k: action_from_k2(k) - act,
        0, k2_max, xtol=1e-14
    )
    for act in I
])

u = 2 * ellipk(k2) * theta / np.pi

sn, cn, _, _ = ellipj(u, k2)

z_initial = 2 * np.arcsin(
    np.clip(np.sqrt(k2) * sn, -1, 1)
)

v_initial = 2 * np.sqrt(k2) * cn


def phase_space_to_action_angle(z, v):

    k2 = v**2 / 4 + np.sin(z / 2)**2

    valid = np.isfinite(k2) & (k2 >= 0) & (k2 < 1)

    k2 = np.clip(k2, 0, 1 - 1e-14)

    action = action_from_k2(k2)

    amplitude = np.arctan2(np.sin(z / 2), v / 2)

    angle = (
        np.pi * ellipkinc(amplitude, k2)
        / (2 * ellipk(k2))
    )

    return (
        np.where(valid, action, np.nan),
        np.where(valid, angle, np.nan)
    )


# ============================================================
# Hamiltonian tracking
# ============================================================

dt = 2 * np.pi / (nu_m * n_substeps)

phase = psi_0 + np.linspace(
    0, 2 * np.pi, 2 * n_substeps + 1
)

modulation_drift = a * np.diff(np.sin(phase))


def one_turn(z, v):

    z = np.array(z, dtype=float, copy=True)
    v = np.array(v, dtype=float, copy=True)

    for j in range(n_substeps):

        z += 0.5 * dt * v + modulation_drift[2*j]

        v -= dt * np.sin(z)

        z += 0.5 * dt * v + modulation_drift[2*j + 1]

    return z, v


# ============================================================
# Hamiltonian fixed point
# ============================================================

def poincare_map(state):

    return np.array(one_turn(*state))


def fixed_point_equation(state):

    return poincare_map(state) - state


centroid = np.array([
    np.mean(z_initial),
    np.mean(v_initial)
])

solution = root(fixed_point_equation, centroid, tol=1e-10)

residual = np.linalg.norm(
    fixed_point_equation(solution.x)
)

if not np.isfinite(residual) or residual > 1e-8:
    raise RuntimeError("Fixed point not found.")

z_fp, v_fp = solution.x

# Check elliptic stability

h = 1e-6

jac = np.column_stack([
    (
        poincare_map(solution.x + delta)
        - poincare_map(solution.x - delta)
    ) / (2 * h)
    for delta in h * np.eye(2)
])

if abs(np.trace(jac)) >= 2:
    raise RuntimeError("Fixed point is not elliptic.")

I_fp, theta_fp = phase_space_to_action_angle(z_fp, v_fp)

if not np.all(np.isfinite([I_fp, theta_fp])):
    raise RuntimeError("Fixed point outside libration domain.")


# ============================================================
# Track equilibrium particles
# ============================================================

n_particles = len(I)

z_traj = np.empty((n_turns + 1, n_particles))
v_traj = np.empty_like(z_traj)

z, v = z_initial.copy(), v_initial.copy()

z_traj[0], v_traj[0] = z, v

for n in tqdm(
    range(1, n_turns + 1),
    desc="Hamiltonian tracking"
):

    z, v = one_turn(z, v)

    z_traj[n], v_traj[n] = z, v


# ============================================================
# Resonant action calculation
# ============================================================

def orbit_area(gamma, action, I_scale):

    x = gamma
    y = (action - I_fp) / I_scale

    radius = np.hypot(x, y)

    if np.max(radius) < 1e-10:
        return 0.0, np.zeros(360)

    angle = np.arctan2(y, x)
    order = np.argsort(angle)

    x, y = x[order], y[order]
    angle, radius = angle[order], radius[order]

    gaps = np.diff(
        np.r_[angle, angle[0] + 2 * np.pi]
    )

    # Reject poorly sampled curves
    if np.max(gaps) > 0.3:
        return np.nan, None

    # Reject irregular radial profiles
    jumps = np.abs(np.roll(radius, -1) - radius)
    close = gaps < 0.02

    if np.any(close):

        roughness = (
            np.quantile(jumps[close], 0.95)
            / max(np.median(radius), 1e-15)
        )

        if roughness > 0.10:
            return np.nan, None

    # Shoelace formula in canonical coordinates
    area = 0.5 * np.abs(np.sum(
        x * np.roll(y, -1)
        - y * np.roll(x, -1)
    )) * I_scale

    profile = np.interp(
        np.linspace(-np.pi, np.pi, 360, endpoint=False),
        angle, radius, period=2 * np.pi
    )

    return area, profile


def compute_resonant_action(z_orbit, v_orbit):

    if not np.all(np.isfinite([z_orbit, v_orbit])):
        return np.nan

    if np.any(np.abs(z_orbit) >= np.pi):
        return np.nan

    action, angle = phase_space_to_action_angle(
        z_orbit, v_orbit
    )

    if not np.all(np.isfinite([action, angle])):
        return np.nan

    # Reject circulating trajectories
    if np.ptp(np.unwrap(angle)) >= 2 * np.pi:
        return np.nan

    gamma = wrap_angle(angle - theta_fp)

    if np.any(np.abs(np.diff(gamma)) > np.pi):
        return np.nan

    I_scale = max(
        np.ptp(action) / max(np.ptp(gamma), 1e-12),
        1e-12
    )

    area, _ = orbit_area(gamma, action, I_scale)

    if not np.isfinite(area):
        return np.nan

    # Check area consistency between trajectory halves
    half = len(gamma) // 2

    area1, profile1 = orbit_area(
        gamma[:half], action[:half], I_scale
    )

    area2, profile2 = orbit_area(
        gamma[half:], action[half:], I_scale
    )

    if not np.all(np.isfinite([area1, area2])):
        return np.nan

    area_error = max(
        abs(area1 - area),
        abs(area2 - area)
    ) / max(area, 1e-15)

    if area_error > 0.05:
        return np.nan

    radial_error = (
        np.linalg.norm(profile1 - profile2)
        / max(
            np.linalg.norm((profile1 + profile2) / 2),
            1e-15
        )
    )

    if radial_error > 0.10:
        return np.nan

    return area / (2 * np.pi)


J = np.array([
    compute_resonant_action(z_traj[:, i], v_traj[:, i])
    for i in tqdm(range(n_particles), desc="Resonant actions")
])

valid = np.isfinite(J)
J_valid = J[valid]

print(f"\nConfiguration: {config.upper()}")
print(f"Valid particles: {len(J_valid)}/{n_particles}")
print(f"Acceptance: {100*np.mean(valid):.2f}%")

if len(J_valid) > 0:
    print(f"Mean J: {np.mean(J_valid):.8e}")
    print(f"Std J: {np.std(J_valid):.8e}")


# ============================================================
# Resonant action distribution
# ============================================================

if len(J_valid) > 0:

    plt.figure(figsize=(8, 5))

    plt.hist(
        J_valid,
        bins=n_bins,
        density=True,
        color="tab:blue",
        edgecolor="black",
        linewidth=0.4,
        alpha=0.8
    )

    plt.xlabel(r"Resonant action $J$", fontsize=20)
    plt.ylabel("Probability density", fontsize=20)
    plt.title(plot_title, fontsize=17)

    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    plt.tight_layout()

    plt.savefig(
        output_dir / f"J_distribution_{tag}.png",
        dpi=300, bbox_inches="tight"
    )

np.savez_compressed(
    output_dir / f"resonant_actions_{tag}.npz",
    J=J,
    J_valid=J_valid,
    valid=valid,
    nu_m=nu_m,
    epsilon=epsilon,
    energy=par.E_s
)

plt.show()
# %%
