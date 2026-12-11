#%%

import os
import importlib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from scipy.special import ellipk, ellipe, ellipj, ellipkinc
from scipy.optimize import brentq, root
from tqdm.auto import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

config = "ww"             # "z", "ww", "als"

nu_m = 0.85
epsilon = 0.0503          # Dimensionless amplitude: a * nu_m

file_path = Path(
    f"./new_attempts/{config}/nu_{nu_m:.3f}/"
    f"isl_eps_{epsilon:.4f}.npz"
)

max_particles = 2000      # None to use all particles
seed = 42

psi_0 = 0.0

# Standard tracking
n_turns = 2000
n_substeps = 200

# Convergence study
run_convergence = False

n_turns_fine = 4000
n_substeps_fine = 400

# Histogram settings
n_bins = 50

# Numerical tolerances
max_angular_gap = 0.3
area_tolerance = 0.05
radial_tolerance = 0.10

output_dir = Path("./equilibrium_distributions") / config
output_dir.mkdir(parents=True, exist_ok=True)

tag = f"nu_{nu_m:.5f}_eps_{epsilon:.7f}"

plot_title = (
    rf"{config.upper()}, "
    rf"$\nu_\mathrm{{m}}={nu_m}$, "
    rf"$a\nu_\mathrm{{m}}={epsilon}$"
)


# ============================================================
# 2. MACHINE PARAMETERS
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

T_mod = 2 * np.pi / omega_m

print("\n" + "=" * 60)
print("EQUILIBRIUM DISTRIBUTION ANALYSIS")
print("=" * 60)

print(f"Configuration: {config.upper()}")
print(f"Energy: {par.E_s / 1e9:.4f} GeV")
print(f"nu_m: {nu_m}")
print(f"epsilon: {epsilon}")
print(f"a * omega_m: {a * omega_m:.6f} s^-1")
print(f"Damping rate: {par.damp_rate}")
print(f"Diffusion coefficient: {par.D}")


# ============================================================
# 3. LOAD STOCHASTIC EQUILIBRIUM DISTRIBUTION
# ============================================================

with np.load(file_path) as data:

    X = np.asarray(data["x"], dtype=float)
    Y = np.asarray(data["y"], dtype=float)

if X.ndim > 1:
    X = X[-1, :]
    Y = Y[-1, :]

n_original = len(X)

particle_indices = np.arange(n_original)

mask = np.isfinite(X) & np.isfinite(Y)

X = X[mask]
Y = Y[mask]
particle_indices = particle_indices[mask]

print(f"\nOriginal particles: {n_original}")
print(f"Finite particles: {len(X)}")

rng = np.random.default_rng(seed)

if max_particles is not None and len(X) > max_particles:

    indices = rng.choice(
        len(X),
        size=max_particles,
        replace=False
    )

    X = X[indices]
    Y = Y[indices]
    particle_indices = particle_indices[indices]

print(f"Selected particles: {len(X)}")

# Do not subtract the centroid.


# ============================================================
# 4. ACTION-ANGLE TRANSFORMATIONS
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
I_max = action_from_k2(k2_max)

mask = (I >= 0) & (I < I_max)

print(f"Outside libration domain: {np.sum(~mask)}")

X = X[mask]
Y = Y[mask]

I = I[mask]
theta = theta[mask]

particle_indices = particle_indices[mask]

if len(I) == 0:
    raise RuntimeError("No valid initial conditions.")


def invert_action(action):

    if action == 0:
        return 0.0

    return brentq(
        lambda k2: action_from_k2(k2) - action,
        0.0,
        k2_max,
        xtol=1e-14
    )


k2 = np.array([
    invert_action(action)
    for action in I
])

K = ellipk(k2)

# Inverse action-angle transformation

u = 2 * K * theta / np.pi

sn, cn, dn, _ = ellipj(u, k2)

Q = (
    2 / par.lambd
    * np.arcsin(
        np.clip(np.sqrt(k2) * sn, -1.0, 1.0)
    )
)

P = 2 * np.sqrt(k2) * par.A * cn

q = np.mod(par.lambd * Q - np.pi, 2 * np.pi)
p = P / par.lambd

z_initial = q - np.pi
v_initial = par.lambd**2 * p / par.omega_s


def phase_space_to_action_angle(z, v):

    """
    Convert dimensionless phase-space coordinates
    (z, v) into unperturbed action-angle coordinates.
    """

    k2_raw = v**2 / 4 + np.sin(z / 2)**2

    valid = (
        np.isfinite(k2_raw)
        & (k2_raw >= 0)
        & (k2_raw < 1)
    )

    k2 = np.clip(k2_raw, 0, 1 - 1e-14)

    I = action_from_k2(k2)

    amplitude = np.arctan2(
        np.sin(z / 2),
        v / 2
    )

    u = ellipkinc(amplitude, k2)

    theta = np.pi * u / (2 * ellipk(k2))

    I = np.where(valid, I, np.nan)
    theta = np.where(valid, theta, np.nan)
    k2 = np.where(valid, k2, np.nan)

    return I, theta, k2


# Check the inverse transformation

H0_theoretical = par.A**2 * (2 * k2 - 1)

H0_reconstructed = (
    0.5 * par.lambd**2 * p**2
    + par.A**2 * np.cos(q)
)

reconstruction_error = np.max(
    np.abs(H0_theoretical - H0_reconstructed)
) / par.A**2

I_check, theta_check, _ = phase_space_to_action_angle(
    z_initial, v_initial
)

X_check = np.sqrt(2 * I_check) * np.cos(theta_check)
Y_check = -np.sqrt(2 * I_check) * np.sin(theta_check)

xy_error = np.max(
    np.hypot(X_check - X, Y_check - Y)
)

print(
    f"Normalized energy reconstruction error: "
    f"{reconstruction_error:.6e}"
)

print(
    f"Maximum X,Y reconstruction error: "
    f"{xy_error:.6e}"
)


# ============================================================
# 5. RESONANT HAMILTONIAN
# ============================================================

def resonant_hamiltonian(I, theta, k2, psi):

    K = ellipk(k2)

    nome = np.exp(
        -np.pi * ellipk(1 - k2) / K
    )

    G = (
        2 * np.pi * par.A
        / (par.lambd * K)
        * np.sqrt(nome) / (1 + nome)
    )

    H0 = par.A**2 * (2 * k2 - 1)

    gamma = theta - psi

    return (
        H0
        + a * omega_m * G * np.cos(gamma)
        - omega_m * I
    )


def energy_from_zv(z, v):

    I, theta, k2 = phase_space_to_action_angle(z, v)

    return resonant_hamiltonian(
        I, theta, k2, psi_0
    )


# Initial resonant energy of each equilibrium particle

H_res = resonant_hamiltonian(
    I, theta, k2, psi_0
)


# ============================================================
# 6. HAMILTONIAN TRACKING
# ============================================================

def make_one_turn(n_steps):

    """
    Construct the symplectic stroboscopic map.

    Dimensionless equations:

        dz/dtau = v + epsilon*cos(psi)
        dv/dtau = -sin(z)
        dpsi/dtau = nu_m
    """

    dt = 2 * np.pi / (nu_m * n_steps)

    phase = psi_0 + np.linspace(
        0,
        2 * np.pi,
        2 * n_steps + 1
    )

    modulation_drift = a * np.diff(np.sin(phase))

    def one_turn(z, v):

        z = np.array(z, dtype=float, copy=True)
        v = np.array(v, dtype=float, copy=True)

        for j in range(n_steps):

            # Half drift
            z += 0.5 * dt * v + modulation_drift[2*j]

            # Kick
            v -= dt * np.sin(z)

            # Half drift
            z += 0.5 * dt * v + modulation_drift[2*j + 1]

        return z, v

    return one_turn


# ============================================================
# 7. HAMILTONIAN FIXED POINT
# ============================================================

def find_fixed_point(one_turn):

    def poincare_map(state):

        z_new, v_new = one_turn(state[0], state[1])

        return np.array([z_new, v_new])

    def fixed_point_equation(state):

        return poincare_map(state) - state

    centroid = np.array([
        np.mean(z_initial),
        np.mean(v_initial)
    ])

    solution = root(
        fixed_point_equation,
        centroid,
        tol=1e-10
    )

    residual = np.linalg.norm(
        fixed_point_equation(solution.x)
    )

    if not np.isfinite(residual) or residual > 1e-8:

        raise RuntimeError(
            "Resonant fixed point not found."
        )

    # Numerical Jacobian of the Poincare map

    jac = np.empty((2, 2))
    h = 1e-6

    for j in range(2):

        delta = np.zeros(2)
        delta[j] = h

        jac[:, j] = (
            poincare_map(solution.x + delta)
            - poincare_map(solution.x - delta)
        ) / (2 * h)

    eigenvalues = np.linalg.eigvals(jac)

    if abs(np.trace(jac)) >= 2:

        raise RuntimeError(
            "The identified fixed point is not elliptic."
        )

    z_fp, v_fp = solution.x

    I_fp, theta_fp, k2_fp = phase_space_to_action_angle(
        z_fp, v_fp
    )

    H_fp = resonant_hamiltonian(
        I_fp, theta_fp, k2_fp, psi_0
    )

    chi = np.arccos(
        np.clip(np.trace(jac) / 2, -1, 1)
    )

    Omega_isl = chi / T_mod

    print("\nResonant fixed point:")
    print(f"q_fp = {z_fp + np.pi:.8e}")
    print(f"p_fp = {v_fp * par.omega_s / par.lambd**2:.8e}")
    print(f"H_fp = {float(H_fp):.8e}")
    print(f"Map eigenvalues: {eigenvalues}")
    print(f"Jacobian determinant: {np.linalg.det(jac):.8f}")
    print(f"Island frequency: {Omega_isl:.8f} s^-1")

    return {
        "z": float(z_fp),
        "v": float(v_fp),
        "I": float(I_fp),
        "theta": float(theta_fp),
        "H": float(H_fp),
        "jac": jac,
        "Omega": Omega_isl
    }


# ============================================================
# 8. TRACK EQUILIBRIUM PARTICLES
# ============================================================

def track_particles(one_turn, turns):

    n_particles = len(z_initial)

    z_traj = np.empty((turns + 1, n_particles))
    v_traj = np.empty_like(z_traj)

    z = z_initial.copy()
    v = v_initial.copy()

    z_traj[0] = z
    v_traj[0] = v

    for n in tqdm(
        range(1, turns + 1),
        desc="Hamiltonian tracking"
    ):

        z, v = one_turn(z, v)

        z_traj[n] = z
        v_traj[n] = v

    return z_traj, v_traj


# ============================================================
# 9. AREA OF INVARIANT CURVES
# ============================================================

def orbit_area(gamma, I_orbit, fixed_point, I_scale):

    """
    Compute the area in the canonical resonant plane
    (gamma, I).

    The action coordinate is rescaled only to improve
    angular coverage and numerical conditioning.
    """

    x = gamma
    y = (I_orbit - fixed_point["I"]) / I_scale

    radius = np.hypot(x, y)

    if np.max(radius) < 1e-10:

        return 0.0, np.zeros(360), "accepted"

    angle = np.arctan2(y, x)

    order = np.argsort(angle)

    x = x[order]
    y = y[order]

    angle = angle[order]
    radius = radius[order]

    # Angular coverage

    angular_gaps = np.diff(
        np.r_[angle, angle[0] + 2 * np.pi]
    )

    if np.max(angular_gaps) > max_angular_gap:

        return np.nan, None, "insufficient angular coverage"

    # Check radial consistency for nearby angular points

    radial_jumps = np.abs(
        np.roll(radius, -1) - radius
    )

    close_angles = angular_gaps < 0.02

    if np.any(close_angles):

        radial_roughness = np.quantile(
            radial_jumps[close_angles],
            0.95
        ) / max(np.median(radius), 1e-15)

        if radial_roughness > radial_tolerance:

            return np.nan, None, "irregular radial profile"

    # Shoelace formula in the rescaled canonical plane

    area_scaled = 0.5 * np.abs(np.sum(
        x * np.roll(y, -1)
        - y * np.roll(x, -1)
    ))

    # Restore the original canonical area

    area = area_scaled * I_scale

    # Interpolate radial profile for convergence checks

    angle_grid = np.linspace(
        -np.pi,
        np.pi,
        360,
        endpoint=False
    )

    radial_profile = np.interp(
        angle_grid,
        angle,
        radius,
        period=2 * np.pi
    )

    return area, radial_profile, "accepted"


# ============================================================
# 10. RESONANT ACTION OF ONE PARTICLE
# ============================================================

def compute_resonant_action(
    z_orbit,
    v_orbit,
    fixed_point
):

    if not (
        np.all(np.isfinite(z_orbit))
        and np.all(np.isfinite(v_orbit))
    ):

        return np.nan, np.nan, "non-finite trajectory"

    # Check whether the orbit remains in the bucket

    if np.any(np.abs(z_orbit) >= np.pi):

        return np.nan, np.nan, "outside RF bucket"

    I_orbit, theta_orbit, _ = (
        phase_space_to_action_angle(z_orbit, v_orbit)
    )

    if not (
        np.all(np.isfinite(I_orbit))
        and np.all(np.isfinite(theta_orbit))
    ):

        return np.nan, np.nan, "outside libration domain"

    # Reject circulating trajectories

    theta_unwrapped = np.unwrap(theta_orbit)

    if np.ptp(theta_unwrapped) >= 2 * np.pi:

        return np.nan, np.nan, "circulating trajectory"

    # Resonant phase relative to the elliptic fixed point

    gamma = wrap_angle(
        theta_orbit - fixed_point["theta"]
    )

    # Reject curves crossing the angular branch cut

    if np.any(np.abs(np.diff(gamma)) > np.pi):

        return np.nan, np.nan, "angular branch crossing"

    # Rescale I to obtain comparable coordinate ranges.
    # This rescaling is removed when computing the area.

    I_scale = max(
        np.ptp(I_orbit) / max(np.ptp(gamma), 1e-12),
        1e-12
    )

    # Full trajectory

    area_full, _, reason = orbit_area(
        gamma,
        I_orbit,
        fixed_point,
        I_scale
    )

    if not np.isfinite(area_full):

        return np.nan, np.nan, reason

    # First and second halves of the trajectory

    half = len(gamma) // 2

    area_first, radius_first, reason_first = orbit_area(
        gamma[:half],
        I_orbit[:half],
        fixed_point,
        I_scale
    )

    area_second, radius_second, reason_second = orbit_area(
        gamma[half:],
        I_orbit[half:],
        fixed_point,
        I_scale
    )

    if not np.isfinite(area_first):

        return np.nan, np.nan, reason_first

    if not np.isfinite(area_second):

        return np.nan, np.nan, reason_second

    # Area convergence

    area_error = max(
        abs(area_first - area_full),
        abs(area_second - area_full)
    ) / max(area_full, 1e-15)

    if area_error > area_tolerance:

        return np.nan, area_error, "area not converged"

    # Radial profile convergence

    radial_error = (
        np.linalg.norm(radius_first - radius_second)
        / max(
            np.linalg.norm(
                0.5 * (radius_first + radius_second)
            ),
            1e-15
        )
    )

    if radial_error > radial_tolerance:

        return np.nan, area_error, "radial profile not converged"

    J = area_full / (2 * np.pi)

    return J, area_error, "accepted"


def compute_all_actions(z_traj, v_traj, fixed_point):

    n_particles = z_traj.shape[1]

    J = np.full(n_particles, np.nan)
    J_error = np.full(n_particles, np.nan)

    reasons = np.empty(n_particles, dtype="U60")

    for i in tqdm(
        range(n_particles),
        desc="Resonant actions"
    ):

        J[i], J_error[i], reasons[i] = (
            compute_resonant_action(
                z_traj[:, i],
                v_traj[:, i],
                fixed_point
            )
        )

    return J, J_error, reasons


# ============================================================
# 11. ACTION ANALYSIS SUMMARY
# ============================================================

def print_action_summary(J, reasons, label):

    valid = np.isfinite(J)

    print("\n" + "=" * 60)
    print(label)
    print("=" * 60)

    print(f"Valid particles: {np.sum(valid)}/{len(J)}")

    print(
        f"Acceptance: "
        f"{100 * np.mean(valid):.2f}%"
    )

    if np.any(valid):

        print(f"Mean J: {np.mean(J[valid]):.8e}")
        print(f"Standard deviation J: {np.std(J[valid]):.8e}")

    print("\nParticle classification:")

    for reason, count in Counter(reasons).most_common():

        print(
            f"{reason:35s}: "
            f"{count:5d} "
            f"({100 * count / len(J):.2f}%)"
        )


# ============================================================
# 12. STANDARD ANALYSIS
# ============================================================

print("\nSTANDARD ANALYSIS")

one_turn = make_one_turn(n_substeps)

fixed_point = find_fixed_point(one_turn)

z_traj, v_traj = track_particles(
    one_turn,
    n_turns
)

J, J_error, reasons = compute_all_actions(
    z_traj,
    v_traj,
    fixed_point
)

J_standard = J.copy()
reasons_standard = reasons.copy()

print_action_summary(
    J,
    reasons,
    "STANDARD TRACKING"
)


# ============================================================
# 13. CONVERGENCE STUDY
# ============================================================

def compare_actions(J_reference, J_test, label):

    common = (
        np.isfinite(J_reference)
        & np.isfinite(J_test)
    )

    print(f"\n{label}")
    print(f"Common valid particles: {np.sum(common)}")

    if not np.any(common):

        print("No common valid particles.")
        return

    relative_difference = (
        np.abs(J_test[common] - J_reference[common])
        / np.maximum(np.abs(J_test[common]), 1e-15)
    )

    print(
        f"Median relative difference: "
        f"{100*np.median(relative_difference):.4f}%"
    )

    print(
        f"95th percentile: "
        f"{100*np.quantile(relative_difference, 0.95):.4f}%"
    )

    print(
        f"Maximum relative difference: "
        f"{100*np.max(relative_difference):.4f}%"
    )


if run_convergence:

    if n_turns_fine <= n_turns:

        raise ValueError(
            "n_turns_fine must be larger than n_turns."
        )

    print("\nFINE ANALYSIS")

    # Free memory before performing the finer tracking

    del z_traj, v_traj

    one_turn_fine = make_one_turn(n_substeps_fine)

    fixed_point_fine = find_fixed_point(one_turn_fine)

    z_traj, v_traj = track_particles(
        one_turn_fine,
        n_turns_fine
    )

    # Fine timestep, but standard tracking duration

    J_fine_short, _, reasons_fine_short = (
        compute_all_actions(
            z_traj[:n_turns + 1],
            v_traj[:n_turns + 1],
            fixed_point_fine
        )
    )

    # Fine timestep and longer tracking duration

    J_fine, J_error_fine, reasons_fine = (
        compute_all_actions(
            z_traj,
            v_traj,
            fixed_point_fine
        )
    )

    print_action_summary(
        J_fine,
        reasons_fine,
        "FINE TRACKING"
    )

    # Isolate timestep dependence

    compare_actions(
        J_standard,
        J_fine_short,
        "TIMESTEP CONVERGENCE"
    )

    # Isolate tracking-duration dependence

    compare_actions(
        J_fine_short,
        J_fine,
        "TRACKING DURATION CONVERGENCE"
    )

    # Use the fine results for the final analysis

    J = J_fine
    J_error = J_error_fine
    reasons = reasons_fine

    fixed_point = fixed_point_fine

    final_turns = n_turns_fine
    final_substeps = n_substeps_fine

else:

    final_turns = n_turns
    final_substeps = n_substeps


# ============================================================
# 14. ORBIT-AVERAGED RESONANT ENERGY
# ============================================================

# Evaluate the resonant Hamiltonian at uniformly spaced
# points of the stroboscopic trajectory.

sample_indices = np.unique(
    np.linspace(0, final_turns, 256, dtype=int)
)

H_traj = energy_from_zv(
    z_traj[sample_indices],
    v_traj[sample_indices]
)

H_mean = np.full(len(J), np.nan)
H_variation = np.full(len(J), np.nan)
H_orbit_std = np.full(len(J), np.nan)

finite_energy = np.all(
    np.isfinite(H_traj),
    axis=0
)

H_mean[finite_energy] = np.mean(
    H_traj[:, finite_energy],
    axis=0
)

H_variation[finite_energy] = np.ptp(
    H_traj[:, finite_energy],
    axis=0
)

H_orbit_std[finite_energy] = np.std(
    H_traj[:, finite_energy],
    axis=0
)

valid = (
    np.isfinite(J)
    & np.isfinite(H_res)
    & np.isfinite(H_mean)
)

J_valid = J[valid]
H_valid = H_res[valid]
H_mean_valid = H_mean[valid]

n_valid = np.sum(valid)

print("\nENERGY AND ACTION STATISTICS")
print(f"Valid paired particles: {n_valid}/{len(J)}")

if n_valid > 0:

    sigma_H = np.std(H_valid)

    median_variation = np.median(
        H_variation[valid]
    )

    print(f"Mean J: {np.mean(J_valid):.8e}")
    print(f"Std J: {np.std(J_valid):.8e}")

    print(f"Mean initial H: {np.mean(H_valid):.8e}")
    print(f"Std initial H: {sigma_H:.8e}")

    print(
        f"Mean orbit-averaged H: "
        f"{np.mean(H_mean_valid):.8e}"
    )

    print(
        f"Std orbit-averaged H: "
        f"{np.std(H_mean_valid):.8e}"
    )

    print(
        f"Median peak-to-peak energy variation: "
        f"{median_variation:.8e}"
    )

    if sigma_H > 0:

        print(
            f"Energy variation / distribution width: "
            f"{median_variation / sigma_H:.6f}"
        )


# ============================================================
# 15. ENERGY-ACTION RELATION
# ============================================================

def linear_fit_statistics(x, y, label):

    coeffs, covariance = np.polyfit(
        x, y, 1, cov=True
    )

    slope, intercept = coeffs

    slope_err = np.sqrt(covariance[0, 0])

    y_fit = slope * x + intercept

    ss_res = np.sum((y - y_fit)**2)
    ss_tot = np.sum((y - np.mean(y))**2)

    R2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    Omega_isl = fixed_point["Omega"]

    relative_difference = (
        abs(abs(slope) - Omega_isl)
        / Omega_isl * 100
    )

    print(f"\n{label}")
    print(f"Slope: {slope:.6f} +/- {slope_err:.6f}")
    print(f"Intercept: {intercept:.6f}")
    print(f"R^2: {R2:.8f}")
    print(f"Island frequency: {Omega_isl:.6f}")
    print(f"Relative difference: {relative_difference:.4f}%")

    return slope, intercept, slope_err, R2


if n_valid >= 3 and np.ptp(J_valid) > 0:

    fit_initial = linear_fit_statistics(
        J_valid,
        H_valid,
        "INITIAL ENERGY VS ACTION"
    )

    fit_mean = linear_fit_statistics(
        J_valid,
        H_mean_valid,
        "ORBIT-AVERAGED ENERGY VS ACTION"
    )

else:

    fit_initial = None
    fit_mean = None


# ============================================================
# 16. PLOTTING FUNCTIONS
# ============================================================

def format_plot(xlabel, ylabel):

    plt.xlabel(xlabel, fontsize=20)
    plt.ylabel(ylabel, fontsize=20)

    plt.title(plot_title, fontsize=17)

    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    plt.tight_layout()


def save_plot(name):

    plt.savefig(
        output_dir / f"{name}_{tag}.png",
        dpi=300,
        bbox_inches="tight"
    )


# ============================================================
# 17. INITIAL RESONANT ENERGY DISTRIBUTION
# ============================================================

finite_H = H_res[np.isfinite(H_res)]

plt.figure(figsize=(8, 5))

plt.hist(
    finite_H,
    bins=n_bins,
    density=True,
    color="tab:blue",
    edgecolor="black",
    linewidth=0.4,
    alpha=0.8
)

format_plot(
    r"$\overline{H}\ [\mathrm{s}^{-1}]$",
    "Probability density"
)

save_plot("H_res_distribution")


# ============================================================
# 18. RESONANT ACTION DISTRIBUTION
# ============================================================

if n_valid > 0:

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

    format_plot(
        r"Resonant action $J$",
        "Probability density"
    )

    save_plot("J_distribution")


# ============================================================
# 19. INITIAL VS ORBIT-AVERAGED ENERGY DISTRIBUTION
# ============================================================

if n_valid > 0:

    plt.figure(figsize=(8, 5))

    bins = np.histogram_bin_edges(
        np.r_[H_valid, H_mean_valid],
        bins=n_bins
    )

    plt.hist(
        H_valid,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color="tab:blue",
        label="Initial energy"
    )

    plt.hist(
        H_mean_valid,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color="tab:orange",
        label="Orbit-averaged energy"
    )

    plt.legend(fontsize=14)

    format_plot(
        r"$\overline{H}\ [\mathrm{s}^{-1}]$",
        "Probability density"
    )

    save_plot("energy_distribution_comparison")


# ============================================================
# 20. INITIAL AND ORBIT-AVERAGED ENERGY VS ACTION
# ============================================================

if fit_initial is not None:

    plt.figure(figsize=(8, 5))

    J_plot = np.linspace(
        J_valid.min(),
        J_valid.max(),
        300
    )

    plt.scatter(
        J_valid,
        H_valid,
        color="tab:blue",
        s=12,
        alpha=0.4,
        label="Initial energy"
    )

    plt.scatter(
        J_valid,
        H_mean_valid,
        color="tab:orange",
        s=12,
        alpha=0.4,
        label="Orbit-averaged energy"
    )

    plt.plot(
        J_plot,
        fit_initial[0] * J_plot + fit_initial[1],
        color="tab:blue",
        linewidth=2
    )

    plt.plot(
        J_plot,
        fit_mean[0] * J_plot + fit_mean[1],
        color="tab:orange",
        linewidth=2
    )

    plt.legend(fontsize=13)

    format_plot(
        r"Resonant action $J$",
        r"Resonant energy $[\mathrm{s}^{-1}]$"
    )

    save_plot("H_vs_J_comparison")


# ============================================================
# 21. ORBIT-AVERAGED ENERGY VS HARMONIC PREDICTION
# ============================================================

if fit_mean is not None:

    plt.figure(figsize=(8, 5))

    H_fp = fixed_point["H"]
    Omega_isl = fixed_point["Omega"]

    J_plot = np.linspace(
        0,
        J_valid.max(),
        300
    )

    # Infer the sign of the local energy-action relation

    sign = np.sign(fit_mean[0])

    H_harmonic = H_fp + sign * Omega_isl * J_plot

    plt.scatter(
        J_valid,
        H_mean_valid,
        color="tab:blue",
        s=15,
        alpha=0.5,
        label="Orbit-averaged energy"
    )

    plt.plot(
        J_plot,
        H_harmonic,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Local harmonic prediction"
    )

    plt.scatter(
        0,
        H_fp,
        marker="x",
        s=80,
        color="black",
        label="Fixed point"
    )

    plt.legend(fontsize=13)

    format_plot(
        r"Resonant action $J$",
        r"$\langle\overline{H}\rangle\ [\mathrm{s}^{-1}]$"
    )

    save_plot("harmonic_prediction")


# ============================================================
# 22. ENERGY FLUCTUATIONS ALONG THE ORBITS
# ============================================================

if n_valid > 0:

    plt.figure(figsize=(8, 5))

    plt.scatter(
        J_valid,
        H_variation[valid],
        color="tab:blue",
        s=15,
        alpha=0.5
    )

    format_plot(
        r"Resonant action $J$",
        r"$\Delta\overline{H}\ [\mathrm{s}^{-1}]$"
    )

    save_plot("energy_fluctuations")


# ============================================================
# 23. STOCHASTIC EQUILIBRIUM VS HAMILTONIAN FIXED POINT
# ============================================================

q_fp = fixed_point["z"] + np.pi

p_fp = (
    fixed_point["v"]
    * par.omega_s / par.lambd**2
)

q_centroid = np.mean(q)
p_centroid = np.mean(p)

print("\nCENTROID DISPLACEMENT")

print(f"q centroid: {q_centroid:.8e}")
print(f"p centroid: {p_centroid:.8e}")

print(f"Delta q: {q_centroid - q_fp:.8e}")
print(f"Delta p: {p_centroid - p_fp:.8e}")

# Displacement relative to the stochastic beam widths

if np.std(q) > 0:

    print(
        f"Delta q / sigma_q: "
        f"{(q_centroid - q_fp)/np.std(q):.6f}"
    )

if np.std(p) > 0:

    print(
        f"Delta p / sigma_p: "
        f"{(p_centroid - p_fp)/np.std(p):.6f}"
    )

plt.figure(figsize=(8, 6))

plt.scatter(
    q,
    p,
    s=8,
    alpha=0.4,
    color="tab:blue",
    label="Stochastic equilibrium"
)

plt.scatter(
    q_centroid,
    p_centroid,
    color="orange",
    marker="x",
    s=120,
    linewidths=2.5,
    label="Equilibrium centroid",
    zorder=5
)

plt.scatter(
    q_fp,
    p_fp,
    color="red",
    marker="x",
    s=120,
    linewidths=2.5,
    label="Hamiltonian fixed point",
    zorder=5
)

plt.legend(fontsize=13)

format_plot(r"$q$", r"$p$")

save_plot("equilibrium_vs_fixed_point")


# ============================================================
# 24. INVARIANT CURVES IN PHYSICAL PHASE SPACE
# ============================================================

valid_indices = np.flatnonzero(valid)
invalid_indices = np.flatnonzero(~valid)

rng_plot = np.random.default_rng(seed)

plot_indices = rng_plot.choice(
    valid_indices,
    size=min(15, len(valid_indices)),
    replace=False
)

plt.figure(figsize=(8, 6))

for i in plot_indices:

    plt.scatter(
        z_traj[:, i] + np.pi,
        v_traj[:, i] * par.omega_s / par.lambd**2,
        s=2,
        alpha=0.6
    )

plt.scatter(
    q_fp,
    p_fp,
    marker="x",
    color="red",
    s=100,
    label="Elliptic fixed point"
)

plt.legend(fontsize=14)

format_plot(r"$q$", r"$p$")

save_plot("invariant_curves")


# ============================================================
# 25. INVARIANT CURVES IN RESONANT COORDINATES
# ============================================================

plt.figure(figsize=(8, 6))

for i in plot_indices:

    I_orbit, theta_orbit, _ = (
        phase_space_to_action_angle(
            z_traj[:, i],
            v_traj[:, i]
        )
    )

    gamma_orbit = wrap_angle(
        theta_orbit - fixed_point["theta"]
    )

    plt.scatter(
        gamma_orbit,
        I_orbit - fixed_point["I"],
        s=2,
        alpha=0.6
    )

plt.scatter(
    0,
    0,
    color="red",
    marker="x",
    s=100,
    label="Elliptic fixed point"
)

plt.legend(fontsize=14)

format_plot(
    r"$\gamma-\gamma_*$",
    r"$I-I_*$"
)

save_plot("invariant_curves_resonant_coordinates")


# ============================================================
# 26. REJECTED PARTICLE DIAGNOSTICS
# ============================================================

if len(invalid_indices) > 0:

    plt.figure(figsize=(8, 6))

    plt.scatter(
        q[valid],
        p[valid],
        color="tab:blue",
        s=10,
        alpha=0.3,
        label="Accepted particles"
    )

    plt.scatter(
        q[~valid],
        p[~valid],
        color="red",
        s=15,
        alpha=0.7,
        label="Rejected particles"
    )

    plt.scatter(
        q_fp,
        p_fp,
        color="black",
        marker="x",
        s=100,
        label="Hamiltonian fixed point"
    )

    plt.legend(fontsize=13)

    format_plot(r"$q$", r"$p$")

    save_plot("accepted_rejected_particles")

    # Plot individual rejected trajectories

    rejected_plot_indices = rng_plot.choice(
        invalid_indices,
        size=min(8, len(invalid_indices)),
        replace=False
    )

    plt.figure(figsize=(8, 6))

    for i in rejected_plot_indices:

        plt.scatter(
            z_traj[:, i] + np.pi,
            v_traj[:, i] * par.omega_s / par.lambd**2,
            s=2,
            alpha=0.5,
            label=f"{i}: {reasons[i]}"
        )

    plt.scatter(
        q_fp,
        p_fp,
        color="black",
        marker="x",
        s=100
    )

    plt.legend(fontsize=9)

    format_plot(r"$q$", r"$p$")

    save_plot("rejected_trajectories")


# ============================================================
# 27. SELECTION BIAS IN ENERGY DISTRIBUTION
# ============================================================

if n_valid > 0 and np.any(~valid):

    plt.figure(figsize=(8, 5))

    bins = np.histogram_bin_edges(
        finite_H,
        bins=n_bins
    )

    plt.hist(
        finite_H,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color="black",
        label="All particles"
    )

    plt.hist(
        H_valid,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2,
        color="tab:blue",
        label="Accepted particles"
    )

    rejected_H = H_res[
        (~valid) & np.isfinite(H_res)
    ]

    if len(rejected_H) > 0:

        plt.hist(
            rejected_H,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color="red",
            label="Rejected particles"
        )

    plt.legend(fontsize=13)

    format_plot(
        r"$\overline{H}\ [\mathrm{s}^{-1}]$",
        "Probability density"
    )

    save_plot("energy_selection_bias")


# ============================================================
# 28. CONVERGENCE PLOTS
# ============================================================

if run_convergence:

    comparisons = [

        (
            J_standard,
            J_fine_short,
            "Timestep convergence",
            "timestep_convergence"
        ),

        (
            J_fine_short,
            J_fine,
            "Tracking duration convergence",
            "duration_convergence"
        )

    ]

    for J_ref, J_test, title, filename in comparisons:

        common = (
            np.isfinite(J_ref)
            & np.isfinite(J_test)
        )

        if not np.any(common):
            continue

        plt.figure(figsize=(7, 6))

        plt.scatter(
            J_ref[common],
            J_test[common],
            s=12,
            alpha=0.5,
            color="tab:blue"
        )

        lower = min(
            J_ref[common].min(),
            J_test[common].min()
        )

        upper = max(
            J_ref[common].max(),
            J_test[common].max()
        )

        plt.plot(
            [lower, upper],
            [lower, upper],
            color="red",
            linestyle="--",
            linewidth=2
        )

        plt.xlabel(r"Reference action $J$", fontsize=18)
        plt.ylabel(r"Refined action $J$", fontsize=18)
        plt.title(title, fontsize=16)

        plt.gca().set_aspect("equal", adjustable="box")

        plt.tight_layout()

        save_plot(filename)


# ============================================================
# 29. SAVE RESULTS
# ============================================================

results = dict(

    H_res=H_res,
    H_mean=H_mean,

    J=J,
    J_error=J_error,

    H_variation=H_variation,
    H_orbit_std=H_orbit_std,

    valid=valid,
    rejection_reasons=reasons,

    H_res_valid=H_valid,
    H_mean_valid=H_mean_valid,
    J_valid=J_valid,

    X=X,
    Y=Y,

    q_initial=q,
    p_initial=p,

    particle_indices=particle_indices,

    q_fp=q_fp,
    p_fp=p_fp,

    H_fp=fixed_point["H"],
    I_fp=fixed_point["I"],
    theta_fp=fixed_point["theta"],

    q_centroid=q_centroid,
    p_centroid=p_centroid,

    Omega_isl=fixed_point["Omega"],
    jacobian=fixed_point["jac"],

    energy=par.E_s,

    nu_m=nu_m,
    epsilon=epsilon,
    a=a,
    omega_m=omega_m,
    psi_0=psi_0,

    n_turns=final_turns,
    n_substeps=final_substeps,

    n_particles=len(J),
    n_valid=n_valid
)

if fit_initial is not None:

    results["fit_initial"] = np.asarray(fit_initial)
    results["fit_mean"] = np.asarray(fit_mean)

if run_convergence:

    results["J_standard"] = J_standard
    results["J_fine_short"] = J_fine_short
    results["J_fine"] = J_fine

    results["reasons_standard"] = reasons_standard
    results["reasons_fine_short"] = reasons_fine_short
    results["reasons_fine"] = reasons_fine

np.savez_compressed(

    output_dir / f"resonant_distributions_{tag}.npz",

    **results
)

print("\n" + "=" * 60)
print("ANALYSIS COMPLETED")
print(f"Results saved in: {output_dir}")
print("=" * 60)

plt.show()
# %%

plt.figure(figsize=(8, 6))

# Hamiltonian invariant curves
for i in plot_indices:

    I_orbit, theta_orbit, _ = (
        phase_space_to_action_angle(
            z_traj[:, i],
            v_traj[:, i]
        )
    )

    gamma_orbit = wrap_angle(
        theta_orbit - fixed_point["theta"]
    )

    plt.scatter(
        gamma_orbit,
        I_orbit - fixed_point["I"],
        color="gray",
        s=1,
        alpha=0.4
    )

# Stochastic equilibrium distribution
gamma_initial = wrap_angle(
    theta - fixed_point["theta"]
)

I_initial = I - fixed_point["I"]

plt.scatter(
    gamma_initial,
    I_initial,
    color="blue",
    s=10,
    alpha=0.5,
    label="Stochastic equilibrium"
)

# Stochastic equilibrium centroid
plt.scatter(
    np.mean(gamma_initial),
    np.mean(I_initial),
    color="orange",
    marker="x",
    s=120,
    linewidths=2.5,
    label="Equilibrium centroid",
    zorder=5
)

# Hamiltonian fixed point
plt.scatter(
    0, 0,
    color="red",
    marker="x",
    s=120,
    linewidths=2.5,
    label="Hamiltonian fixed point",
    zorder=5
)

plt.xlabel(r"$\gamma-\gamma_*$", fontsize=20)
plt.ylabel(r"$I-I_*$", fontsize=20)

plt.title(plot_title, fontsize=17)

plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.legend(fontsize=13)
plt.tight_layout()

save_plot("equilibrium_and_invariant_curves")

plt.show()

# %%
