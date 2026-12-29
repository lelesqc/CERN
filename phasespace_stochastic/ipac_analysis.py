# %%

import os
import glob
import numpy as np
import importlib
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

config_data = "als"       # "z", "ww", "als"
folder_type = "eps"      # "eps": scansione di nu_m
                         # "nu":  scansione di epsilon

params_module = (
    "params_als" if config_data == "als"
    else f"params_fcc_{config_data}"
)

Params = importlib.import_module(params_module).Params
par = Params()

base_dir = f"./corrected_noise/{config_data}"

if folder_type == "eps":
    folder_prefix = "eps_"
    file_prefix = "isl_nu_"

elif folder_type == "nu":
    folder_prefix = "nu_"
    file_prefix = "isl_eps_"

else:
    raise ValueError("folder_type must be 'eps' or 'nu'")

folders = sorted(glob.glob(
    os.path.join(base_dir, f"{folder_prefix}*")
))

folders = [
    folder for folder in folders
    if os.path.isdir(folder)
    and glob.glob(os.path.join(folder, f"{file_prefix}*.npz"))
]

if len(folders) != 1:
    raise ValueError(
        f"{len(folders)} folders found:\n"
        + "\n".join(folders)
        + "\nSelect the desired folder."
    )

folder_path = folders[0]

# fixed parameter
fixed_value = float(
    os.path.basename(folder_path).removeprefix(folder_prefix)
)

file_list = glob.glob(
    os.path.join(folder_path, f"{file_prefix}*.npz")
)

pairs = sorted(
    (
        float(
            os.path.basename(file)
            .removeprefix(file_prefix)
            .removesuffix(".npz")
        ),
        file
    )
    for file in file_list
)

file_list = [file for _, file in pairs]

param_values = np.array([value for value, _ in pairs])

# --------------------------------------------------

if folder_type == "eps":
    epsilon_fixed = fixed_value * par.omega_s

    xlabel = r"$\nu_{\mathrm{m}}$"
    title = (
        rf"$a\omega_\mathrm{{m}} = "
        rf"{epsilon_fixed:.1f}\,\mathrm{{s}}^{{-1}}$"
    )
    filename_out = "eq_emittance_fixed_eps_constrained.png"

else:
    nu_fixed = fixed_value
    param_values *= par.omega_s

    xlabel = r"$a\omega_{\mathrm{m}}$ [$\mathrm{s}^{-1}$]"
    title = rf"$\nu_\mathrm{{m}} = {nu_fixed:.2f}$"
    filename_out = "eq_emittance_fixed_nu_extended.png"

print(f"Configuration: {config_data}")
print(f"Folder: {folder_path}")
print(f"Number of points: {len(file_list)}")
print(f"Range: {param_values.min():.5f} - {param_values.max():.5f}")

if len(file_list) != len(param_values):
    raise ValueError(
        f"{len(file_list)} files found, but"
        f"{len(param_values)} points are expected."
    )

emittance_list = []

for file_path in file_list:
    with np.load(file_path) as data:
        x = data["x"]
        y = data["y"]

    x_data = x if x.ndim == 1 else x[-1, :]
    y_data = y if y.ndim == 1 else y[-1, :]

    X = np.vstack([
        x_data - np.mean(x_data),
        y_data - np.mean(y_data)
    ])

    covariance = np.cov(X)
    emittance = np.sqrt(np.linalg.det(covariance))
    emittance_list.append(emittance)

ys = np.asarray(emittance_list) * 1e3
xs = np.asarray(param_values)

# --------------------------------------------------
# Fit
# --------------------------------------------------

if folder_type == "eps":

    # eps_eq = c * (nu_m - 1)
    def linear_constrained(nu, c):
        return c * (nu - 1.0)

    popt, pcov = curve_fit(
        linear_constrained,
        xs,
        ys
    )

    c = popt[0]
    c_err = np.sqrt(pcov[0, 0])

    print("\nFit lineare vincolato:")
    print(f"c = {c:.6f} +/- {c_err:.6f}")

    x_plot = np.linspace(xs.min(), xs.max(), 200)
    y_plot = linear_constrained(x_plot, c)

    exponent = int(np.floor(np.log10(abs(c_err))))
    decimals = 1 if exponent == 0 else -exponent

    c_str = f"{round(float(c), decimals):.{max(0, decimals)}f}"

    equation_label = (
        rf"${c_str}(\nu_\mathrm{{m}}-1)$"
    )

else:

    # eps_eq = y0 + A * x**b

    def power_law(x, y0, A, b):
        return y0 + A * x**b

    p0 = [
        max(0.0, ys.min() * 0.8),
        max(ys.max() - ys.min(), 1e-6),
        -1.0
    ]

    bounds = (
        [0.0, 0.0, -15.0],
        [ys.min(), np.inf, -0.1]
    )

    popt, pcov = curve_fit(
        power_law,
        xs,
        ys,
        p0=p0,
        bounds=bounds,
        maxfev=50000
    )


    x_plot = np.linspace(xs.min(), xs.max(), 200)
    y_plot = power_law(x_plot, *popt)

    y0_fit, A_fit, b_fit = popt
    y0_err, A_err, b_err = np.sqrt(np.diag(pcov))

    print("\nPower-law fit with offset:")
    print(f"A = {y0_fit:.6f} +/- {y0_err:.6f}")
    print(f"B = {A_fit:.6e} +/- {A_err:.6e}")
    print(f"p = {b_fit:.6f} +/- {b_err:.6f}")

    
    def get_decimals(error):
        exponent = int(np.floor(np.log10(abs(error))))
        return 1 if exponent == 0 else -exponent

    def format_value(value, decimals):
        return f"{round(float(value), decimals):.{max(0, decimals)}f}"

    y0_decimals = get_decimals(y0_err)
    b_decimals = get_decimals(b_err)

    if 1 <= A_err < 200:
        A_decimals = 1 - int(np.floor(np.log10(A_err)))
    else:
        A_decimals = get_decimals(A_err)

    y0_str = format_value(y0_fit, y0_decimals)
    b_str = format_value(b_fit, b_decimals)

    exponent = int(np.floor(np.log10(abs(A_fit)))) if A_fit != 0 else 0
    mantissa = A_fit / 10**exponent

    if -1 <= exponent < 2:
        B_str = format_value(A_fit, A_decimals)
    else:
        mantissa_str = format_value(mantissa, A_decimals + exponent)
        B_str = rf"{mantissa_str} \cdot 10^{{{exponent}}}"

    equation_label = (
        rf"${y0_str} + "
        rf"({B_str}\,\mathrm{{s}}^{{{b_str}}})"
        rf"\cdot (a\omega_\mathrm{{m}})^{{{b_str}}}$"
    )

# --------------------------------------------------

plt.figure(figsize=(10, 5))

if folder_type == "nu":
    plt.axhline(
        y=y0_fit,
        color="gray",
        linestyle="--",
        linewidth=2.5,
        alpha=1,
        zorder=1
    )
    plt.xlabel(r"$a\omega_\text{m}$ [$\text{s}^{-1}$]", fontsize=20)
elif folder_type == "eps":
    plt.xlabel(r"$\nu_\text{m}$", fontsize=20)


plt.scatter(
    xs, ys,
    color="blue",
    s=80,
    label="Simulation",
    zorder=3
)

plt.plot(
    x_plot, y_plot,
    color="blue",
    linewidth=2.5,
    label=equation_label,
    zorder=2
)

plt.ylabel(r"Equilibrium emittance $[10^{-3}]$", fontsize=20)
plt.title(title, fontsize=20)

plt.xticks(fontsize=18)
plt.yticks(fontsize=18)

plt.legend(fontsize=18)
plt.grid(False)
plt.tight_layout()

output_dir = f"./../../Desktop/plots/{'ALS' if config_data == 'als' else f'FCC_ee_{config_data.upper()}'}"
os.makedirs(output_dir, exist_ok=True)

#plt.savefig(os.path.join(output_dir, filename_out), dpi=300, bbox_inches="tight")


# -------- Save fit results to TXT --------

"""txt_path = os.path.join(
    output_dir,
    filename_out.replace(".png", ".txt")
)

with open(txt_path, "w") as f:
    f.write(f"Configuration: {config_data}\n")
    f.write(f"Folder: {folder_path}\n")
    f.write(f"Number of points: {len(xs)}\n")
    f.write(f"Range: {xs.min():.5f} - {xs.max():.5f}\n\n")

    if folder_type == "nu":
        f.write("Power-law fit with offset:\n")
        f.write(f"A = {y0_fit:.6f} +/- {y0_err:.6f}\n")
        f.write(f"B = {A_fit:.6e} +/- {A_err:.6e}\n")
        f.write(f"p = {b_fit:.6f} +/- {b_err:.6f}\n")

    elif folder_type == "eps":
        f.write("Linear fit:\n")
        f.write(f"m = {m:.6f} +/- {m_err:.6f}\n")
        f.write(f"q = {q:.6f} +/- {q_err:.6f}\n")
        f.write(
            f"m + q = {sum_mq:.6f} +/- {sum_mq_err:.6f}\n"
        )

print(f"Fit results saved in: {txt_path}")"""


plt.show()