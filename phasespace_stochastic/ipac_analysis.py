
import numpy as np
import matplotlib.pyplot as plt
import os
import importlib
from scipy.stats import linregress, skew, kurtosis

config = "als"
os.environ["MACHINE"] = "ALS"
os.environ["CONFIG"] = config
os.environ["THERMAL_BATH"] = "yes"
os.environ["MODULATION"] = "yes"

if config != "als":
    os.environ["PARAMS_MODULE"] = f"params_fcc_{config}"
else:
    os.environ["PARAMS_MODULE"] = f"params_{config}"

params_module = os.environ.get("PARAMS_MODULE")
params = importlib.import_module(params_module)
par = params.Params()

nu = 0.94

#base_dir = "./ipac_simulations/a_0.03"
#list_nu = np.load(base_dir + "/nu_0.87/final_distr_cen.npz")
base_dir = f"./other_config/{config}/nu_{nu}/eps_0.028/"
list_nu = np.load(base_dir + "full_distr_cen.npz")
x_nu = list_nu["x"]
y_nu = list_nu["y"]

omega_m = nu * par.omega_s
T_s = 2 * np.pi / par.omega_s
dt = T_s / par.N
T_mod = 2 * np.pi / omega_m
steps = int(round(T_mod / dt))
n_steps = steps * par.N_turn

times = np.linspace(0, dt * n_steps, x_nu.shape[0])

moments_3 = {
    'x^3': [],  
         
    'y^3': []   
}

# Order 4
moments_4 = {
    'x^4': [],
    'x^2 y^2': [],  
    'y^4': []       
}

for i in range(times.shape[0]):
    x_raw = x_nu[i, :]
    y_raw = y_nu[i, :]
    
    x = x_raw - np.mean(x_raw)
    y = y_raw - np.mean(y_raw)
    
    sig_x = np.std(x)
    sig_y = np.std(y)
    
    if sig_x == 0: sig_x = 1e-9
    if sig_y == 0: sig_y = 1e-9
    
    moments_3['x^3'].append(   np.mean(x**3)        / sig_x**3 )
    #moments_3['x^2 y'].append( np.mean(x**2 * y**1) / (sig_x**2 * sig_y**1) )
    #moments_3['x y^2'].append( np.mean(x**1 * y**2) / (sig_x**1 * sig_y**2) )
    moments_3['y^3'].append(   np.mean(y**3)        / sig_y**3 )
    
    moments_4['x^4'].append(     np.mean(x**4)        / sig_x**4 )
    #moments_4['x^3 y'].append(   np.mean(x**3 * y**1) / (sig_x**3 * sig_y**1) )
    moments_4['x^2 y^2'].append( np.mean(x**2 * y**2) / (sig_x**2 * sig_y**2) )
    #moments_4['x y^3'].append(   np.mean(x**1 * y**3) / (sig_x**1 * sig_y**3) )
    moments_4['y^4'].append(     np.mean(y**4)        / sig_y**4 )

plt.figure(figsize=(10, 6))

plt.title(rf"Center, $\nu_m$ = {nu}", fontsize=14)

for label, data in moments_3.items():
    plt.plot(times, data, label=f"${label}$", lw=1.5, alpha=0.8)

plt.xlabel("Time [s]")
plt.ylabel("3rd Order Moments (Skewness)")
plt.axhline(0, color='k', linestyle='--', alpha=0.5, label='Gaussian (0)')
plt.legend(loc='upper right', ncol=4, fontsize='small')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.figure(figsize=(10, 6))
plt.title(rf"Center, $\nu_m$ = {nu}", fontsize=14)

for label, data in moments_4.items():
    ls = '--' if ('x^3' in label or 'y^3' in label) else '-'
    plt.plot(times, data, label=f"${label}$", linestyle=ls, lw=1.5, alpha=0.8)

plt.xlabel("Time [s]")
plt.ylabel("4th Order Moments (Kurtosis)")

plt.axhline(3, color='gray', linestyle=':', alpha=0.5, label='Pure Gaussian (3)')
plt.axhline(1, color='gray', linestyle='-.', alpha=0.5, label='Mixed Gaussian (1)')

plt.legend(loc='upper right', ncol=5, fontsize='small')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %%

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
import importlib

config = "als"
os.environ["MACHINE"] = "ALS"
os.environ["CONFIG"] = config
os.environ["THERMAL_BATH"] = "yes"
os.environ["MODULATION"] = "yes"
if config != "als":
    os.environ["PARAMS_MODULE"] = f"params_fcc_{config}"
else:
    os.environ["PARAMS_MODULE"] = f"params_{config}"

params_module = os.environ.get("PARAMS_MODULE")
params = importlib.import_module(params_module)
par = params.Params()

nu = 0.94

base_dir = f"./other_config/{config}/nu_{nu}/"
list_nu = np.load(base_dir + "eps_0.028/full_distr_cen.npz")
x_nu = list_nu["x"]
y_nu = list_nu["y"]

print(x_nu.shape[0])

omega_m = nu * par.omega_s
T_s = 2 * np.pi / par.omega_s
dt = T_s / par.N
T_mod = 2 * np.pi / omega_m
steps = int(round(T_mod / dt))
n_steps = steps * par.N_turn

times = np.linspace(0, dt * n_steps, x_nu.shape[0])

moments_sim = {'x^4': [], 'y^4': [], 'x^2 y^2': [], 'x^3 y': [], 'x y^3': []}
moments_theo = {'x^4': [], 'y^4': [], 'x^2 y^2': [], 'x^3 y': [], 'x y^3': []}

for i in range(times.shape[0]):
    x_raw = x_nu[i, :]
    y_raw = y_nu[i, :]
    
    x = x_raw - np.mean(x_raw)
    y = y_raw - np.mean(y_raw)
    sig_x = np.std(x)
    sig_y = np.std(y)
    
    if sig_x == 0: sig_x = 1e-9
    if sig_y == 0: sig_y = 1e-9

    rho = np.mean(x * y) / (sig_x * sig_y)
    
    moments_theo['x^4'].append(3.0)
    moments_theo['y^4'].append(3.0)
    moments_theo['x^2 y^2'].append(1.0 + 2.0 * rho**2)
    moments_theo['x^3 y'].append(3.0 * rho)
    moments_theo['x y^3'].append(3.0 * rho)
    
    moments_sim['x^4'].append(     np.mean(x**4)        / sig_x**4 )
    moments_sim['y^4'].append(     np.mean(y**4)        / sig_y**4 )
    moments_sim['x^2 y^2'].append( np.mean(x**2 * y**2) / (sig_x**2 * sig_y**2) )
    moments_sim['x^3 y'].append(   np.mean(x**3 * y**1) / (sig_x**3 * sig_y**1) )
    moments_sim['x y^3'].append(   np.mean(x**1 * y**3) / (sig_x**1 * sig_y**3) )

fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.set_title(r"Pure 4th Order Moments", fontsize=14)

c_x4 = 'tab:blue'
c_y4 = 'tab:purple'

ax1.plot(times, moments_sim['x^4'], color=c_x4, label=r'$\langle x^4 \rangle$', lw=1, alpha=0.9)
ax1.plot(times, moments_sim['y^4'], color=c_y4, label=r'$\langle y^4 \rangle$', lw=1, alpha=0.9)
ax1.axhline(3.0, color='gray', linestyle='--', lw=1, label=r'$E(x^4), E(y^4) = 3$')
ax1.set_xlabel("Time [s]", fontsize=12)
ax1.set_ylabel("Normalized Pure Moment", fontsize=12)
#ax1.set_ylim(2.8, 3.8) 
ax1.grid(True, linestyle='--', alpha=0.4)
ax1.legend(loc='upper right', fontsize='medium', frameon=True)

plt.tight_layout()
plt.show()

fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.set_title(r"Mixed 4th Order Moments", fontsize=14)

c_x2y2 = 'tab:green'
c_x3y  = 'tab:orange'
c_xy3  = 'tab:red'

ax2.plot(times, moments_sim['x^2 y^2'], color=c_x2y2, label=r'$\langle x^2 y^2 \rangle$', lw=1)
#ax2.plot(times, moments_sim['x^3 y'],   color=c_x3y,  label=r'$\langle x^3 y \rangle$',   lw=1)
#ax2.plot(times, moments_sim['x y^3'],   color=c_xy3,  label=r'$\langle x y^3 \rangle$',   lw=1)

ax2.plot(times, moments_theo['x^2 y^2'], color=c_x2y2, linestyle='--', lw=1, alpha=0.6)
#ax2.plot(times, moments_theo['x^3 y'],   color=c_x3y,  linestyle='--', lw=1, alpha=0.6)
#ax2.plot(times, moments_theo['x y^3'],   color=c_xy3,  linestyle='--', lw=1, alpha=0.6)

# Formatting
ax2.set_xlabel("Time [s]", fontsize=12)
ax2.set_ylabel("Normalized Mixed Moment", fontsize=12)
#ax2.set_ylim(2.0, 3.5) 
ax2.grid(True, linestyle='--', alpha=0.4)

legend_sim = ax2.legend(loc='upper right', fontsize='medium', frameon=True)
ax2.add_artist(legend_sim)

line_even = Line2D([0], [0], color=c_x2y2, linestyle='--', lw=1, label=r'$E[x^2 y^2] = 1 + 2\rho^2(t)$')
line_odd  = Line2D([0], [0], color=c_xy3,  linestyle='--', lw=1, label=r'$E[x^3 y], E[x y^3] = 3\rho(t)$')

ax2.legend(handles=[line_even, line_odd], loc='upper left', fontsize='medium', 
           frameon=True)

plt.tight_layout()
plt.show()

#%%

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
import importlib
from scipy.stats import skew, kurtosis

os.environ["MACHINE"] = "FCC"
os.environ["THERMAL_BATH"] = "yes"
os.environ["MODULATION"] = "yes"
os.environ["PARAMS_MODULE"] = "params_fcc"

params_module = os.environ.get("PARAMS_MODULE")
params = importlib.import_module(params_module)
par = params.Params()

base_dir = "./ipac_simulations/eps_0.028"
folder_nu = "nu_0.88"  # Il valore rappresentativo che abbiamo scelto

data_isl = np.load(os.path.join(base_dir, folder_nu, "final_distr_isl.npz"))
x_isl = data_isl["x"]

data_cen = np.load(os.path.join(base_dir, folder_nu, "final_distr_cen.npz"))
x_cen = data_cen["x"]

omega_m = float(folder_nu.split("_")[1]) * par.omega_s
T_s = 2 * np.pi / par.omega_s
dt = T_s / par.N
T_mod = 2 * np.pi / omega_m
steps = int(round(T_mod / dt))
n_steps = steps * par.N_turn

times = np.linspace(0, dt * n_steps, x_isl.shape[0])

skew_cen, skew_isl = [], []
kurt_cen, kurt_isl = [], []

for i in range(times.shape[0]):
    xi_cen = x_cen[i, :]
    xi_isl = x_isl[i, :]
    
    skew_cen.append(skew(xi_cen))
    skew_isl.append(skew(xi_isl))
    
    kurt_cen.append(kurtosis(xi_cen, fisher=True))
    kurt_isl.append(kurtosis(xi_isl, fisher=True))

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10, 5.5), sharex=True)

color_cen = 'gray'
color_isl = 'tab:blue'

ax1.plot(times, skew_isl, color=color_isl, label=r'Island', lw=2, alpha=0.9)
ax1.plot(times, skew_cen, color=color_cen, label=r'Centre', lw=2, alpha=0.9)
ax1.axhline(0.0, color='black', linestyle='--', lw=1.5, label='Gaussian profile')

ax1.set_ylabel(r"Skewness", fontsize=14)
ax1.tick_params(axis='both', which='major', labelsize=12)
ax1.grid(True, linestyle='--', alpha=0.4)

ax1.legend(loc='lower right', fontsize=12, frameon=True, ncol=3)

ax2.plot(times, kurt_isl, color=color_isl, lw=2, alpha=0.9)
ax2.plot(times, kurt_cen, color=color_cen, lw=2, alpha=0.9)
ax2.axhline(0.0, color='black', linestyle='--', lw=1.5)

ax2.set_xlabel("Time [s]", fontsize=14)
ax2.set_ylabel(r"Excess Kurtosis", fontsize=14)
ax2.tick_params(axis='both', which='major', labelsize=12)
ax2.grid(True, linestyle='--', alpha=0.4)

plt.subplots_adjust(hspace=0.1)
plt.tight_layout()

plt.show()

# %%

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
import importlib

# --- CONFIGURATION ---
os.environ["MACHINE"] = "FCC"
os.environ["THERMAL_BATH"] = "yes"
os.environ["MODULATION"] = "yes"
os.environ["PARAMS_MODULE"] = "params_fcc"

params_module = os.environ.get("PARAMS_MODULE")
params = importlib.import_module(params_module)
par = params.Params()

base_dir = "./ipac_simulations/eps_0.028"
folder_nu = "nu_0.87"

data_isl = np.load(os.path.join(base_dir, folder_nu, "final_distr_isl.npz"))
x_isl, y_isl = data_isl["x"], data_isl["y"]

data_cen = np.load(os.path.join(base_dir, folder_nu, "final_distr_cen.npz"))
x_cen, y_cen = data_cen["x"], data_cen["y"]

omega_m = 0.87 * par.omega_s
T_s = 2 * np.pi / par.omega_s
dt = T_s / par.N
T_mod = 2 * np.pi / omega_m
steps = int(round(T_mod / dt))
n_steps = steps * par.N_turn

times = np.linspace(0, dt * n_steps, x_isl.shape[0])

delta_x3_cen, delta_y3_cen, delta_x2y_cen = [], [], []
delta_x4_cen, delta_y4_cen = [], []

delta_x3_isl, delta_y3_isl, delta_x2y_isl = [], [], []
delta_x4_isl, delta_y4_isl = [], []

for i in range(times.shape[0]):
    xc = x_cen[i, :] - np.mean(x_cen[i, :])
    yc = y_cen[i, :] - np.mean(y_cen[i, :])
    sx_c, sy_c = np.std(xc), np.std(yc)
    if sx_c == 0: sx_c = 1e-9
    if sy_c == 0: sy_c = 1e-9
    rho_c = np.mean(xc * yc) / (sx_c * sy_c)
    
    delta_x3_cen.append(np.mean(xc**3) / sx_c**3 - 0.0)
    delta_y3_cen.append(np.mean(yc**3) / sy_c**3 - 0.0)
    delta_x2y_cen.append(np.mean(xc**2 * yc) / (sx_c**2 * sy_c) - 0.0)
    delta_x4_cen.append(np.mean(xc**4) / sx_c**4 - 3.0)
    delta_y4_cen.append(np.mean(yc**4) / sy_c**4 - 3.0)

    xi = x_isl[i, :] - np.mean(x_isl[i, :])
    yi = y_isl[i, :] - np.mean(y_isl[i, :])
    sx_i, sy_i = np.std(xi), np.std(yi)
    if sx_i == 0: sx_i = 1e-9
    if sy_i == 0: sy_i = 1e-9
    rho_i = np.mean(xi * yi) / (sx_i * sy_i)
    
    delta_x3_isl.append(np.mean(xi**3) / sx_i**3 - 0.0)
    delta_y3_isl.append(np.mean(yi**3) / sy_i**3 - 0.0)
    delta_x2y_isl.append(np.mean(xi**2 * yi) / (sx_i**2 * sy_i) - 0.0)
    delta_x4_isl.append(np.mean(xi**4) / sx_i**4 - 3.0)
    delta_y4_isl.append(np.mean(yi**4) / sy_i**4 - 3.0)

plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10, 6), sharex=True)

c_isl = 'blue'
c_cen = 'gray'

ls_x = '-'      # Solid for X
ls_y = '--'     # Dashed for Y
ls_xy = '-.'    # Dash-dot for mixed X^2 Y^2

ax1.plot(times, delta_x3_isl, color=c_isl, linestyle=ls_x, lw=2, alpha=0.7)
ax1.plot(times, delta_y3_isl, color=c_isl, linestyle=ls_y, lw=2, alpha=0.7)
ax1.plot(times, delta_x3_cen, color=c_cen, linestyle=ls_x, lw=2, alpha=0.7)
ax1.plot(times, delta_y3_cen, color=c_cen, linestyle=ls_y, lw=2, alpha=0.7)
#ax1.plot(times, delta_x2y_isl, color="tab:blue", linestyle=ls_xy, lw=2, alpha=0.7)
#ax1.plot(times, delta_x2y_cen, color="dimgrey", linestyle=ls_xy, lw=2, alpha=0.7)

ax1.axhline(0.0, color='black', linestyle=':', lw=2)
ax1.set_ylabel(r"$\Delta$ Skewness", fontsize=18)
ax1.set_ylim(-1, 1)
ax1.grid(False)

ax2.plot(times, delta_x4_isl, color=c_isl, linestyle=ls_x, lw=2, alpha=0.7)
ax2.plot(times, delta_y4_isl, color=c_isl, linestyle=ls_y, lw=2, alpha=0.7)
ax2.plot(times, delta_x4_cen, color=c_cen, linestyle=ls_x, lw=2, alpha=0.7)
ax2.plot(times, delta_y4_cen, color=c_cen, linestyle=ls_y, lw=2, alpha=0.7)

ax2.axhline(0.0, color='black', linestyle=':', lw=2)
ax2.set_xlabel("Time [s]", fontsize=18)
ax2.set_ylabel(r"$\Delta$ Kurtosis", fontsize=18)
ax2.set_ylim(-1, 1)
ax2.grid(False)

leg_style = [
    Line2D([0], [0], color='black', linestyle=ls_x, lw=2, label=r'$X$'),
    Line2D([0], [0], color='black', linestyle=ls_y, lw=2, label=r'$Y$'),
]
leg_color = [
    Line2D([0], [0], color='blue', lw=2),
    Line2D([0], [0], color=c_cen, lw=2)
]

labels_color = ['Island', 'Centre']

l1 = ax1.legend(handles=leg_style, loc='lower right', fontsize=14, frameon=True, ncols=3)

from matplotlib.legend_handler import HandlerTuple

l2 = ax2.legend(handles=leg_color, labels=labels_color, loc='lower right', 
                fontsize=14, frameon=True, ncols=2)
plt.subplots_adjust(hspace=0.025)
ax1.yaxis.get_major_ticks()[0].label1.set_visible(False) 

plt.show()


# %%


import numpy as np
import os

data_isl = np.load("./ipac_simulations/eps_0.028/nu_0.87/final_distr_isl.npz")
x = data_isl["x"][-1, :] - np.mean(data_isl["x"][-1, :])
y = data_isl["y"][-1, :] - np.mean(data_isl["y"][-1, :])

sx = np.std(x)
sy = np.std(y)
rho = np.mean(x * y) / (sx * sy)

print(f"Correlation rho: {rho:.4f}\n")

def check_moment(name, value, theory):
    diff = value - theory
    print(f"{name:15} | Sim: {value:8.4f} | Theory: {theory:8.4f} | Delta: {diff:8.4f}")
    return diff

# --- 3rd order ---
check_moment("<x^2 y>", np.mean(x**2 * y) / (sx**2 * sy), 0.0)
check_moment("<x y^2>", np.mean(x * y**2) / (sx * sy**2), 0.0)

print("-" * 60)

# --- 4th order ---
check_moment("<x^3 y>", np.mean(x**3 * y) / (sx**3 * sy), 3 * rho)
check_moment("<x y^3>", np.mean(x * y**3) / (sx * sy**3), 3 * rho)
check_moment("<x^2 y^2>", np.mean(x**2 * y**2) / (sx**2 * sy**2), 1 + 2*rho**2)

print("-" * 60)

check_moment("<x^3 y^2>", np.mean(x**3 * y**2) / (sx**3 * sy**2), 0.0)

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

base_dir = f"./new_attempts/{config_data}"

# --------------------------------------------------
# Individuazione automatica dei dati
# --------------------------------------------------

if folder_type == "eps":
    folder_prefix = "eps_"
    file_prefix = "isl_nu_"

elif folder_type == "nu":
    folder_prefix = "nu_"
    file_prefix = "isl_eps_"

else:
    raise ValueError("folder_type deve essere 'eps' oppure 'nu'")

folders = sorted(glob.glob(
    os.path.join(base_dir, f"{folder_prefix}*")
))

# Considera soltanto cartelle contenenti file validi
folders = [
    folder for folder in folders
    if os.path.isdir(folder)
    and glob.glob(os.path.join(folder, f"{file_prefix}*.npz"))
]

if len(folders) != 1:
    raise ValueError(
        f"Trovate {len(folders)} cartelle compatibili:\n"
        + "\n".join(folders)
        + "\nSeleziona esplicitamente la cartella desiderata."
    )

folder_path = folders[0]

# Parametro mantenuto costante
fixed_value = float(
    os.path.basename(folder_path).removeprefix(folder_prefix)
)

# File della scansione
file_list = glob.glob(
    os.path.join(folder_path, f"{file_prefix}*.npz")
)


# Estrae i valori dai nomi dei file e li ordina numericamente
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

# Mantiene l'ordine corretto dei file
file_list = [file for _, file in pairs]

# Estrae i valori effettivi dei parametri dai nomi dei file
param_values = np.array([value for value, _ in pairs])

# --------------------------------------------------
# Conversione e titoli
# --------------------------------------------------

if folder_type == "eps":
    # Scansione di nu_m a epsilon fisica costante
    epsilon_fixed = fixed_value * par.omega_s

    xlabel = r"$\nu_{\mathrm{m}}$"
    title = (
        rf"$a\omega_\mathrm{{m}} = "
        rf"{epsilon_fixed:.1f}\,\mathrm{{s}}^{{-1}}$"
    )
    filename_out = "eq_emittance_fixed_eps_constrained.png"

else:
    # Scansione di epsilon fisica a nu_m costante
    nu_fixed = fixed_value
    param_values *= par.omega_s

    xlabel = r"$a\omega_{\mathrm{m}}$ [$\mathrm{s}^{-1}$]"
    title = rf"$\nu_\mathrm{{m}} = {nu_fixed:.2f}$"
    filename_out = "eq_emittance_fixed_nu_extended.png"

print(f"Configurazione: {config_data}")
print(f"Cartella: {folder_path}")
print(f"Numero di punti: {len(file_list)}")
print(f"Intervallo: {param_values.min():.5f} - {param_values.max():.5f}")

if len(file_list) != len(param_values):
    raise ValueError(
        f"Trovati {len(file_list)} file, ma sono attesi "
        f"{len(param_values)} punti."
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

    # Legge lineare vincolata: eps_eq = c * (nu_m - 1)
    def linear_constrained(nu, c):
        return c * (nu - 1.0)

    popt, pcov = curve_fit(
        linear_constrained,
        xs,
        ys
    )

    c = popt[0]
    c_err = np.sqrt(pcov[0, 0])

    # Risultati del fit
    print("\nFit lineare vincolato:")
    print(f"c = {c:.6f} +/- {c_err:.6f}")

    # Curva del fit
    x_plot = np.linspace(xs.min(), xs.max(), 200)
    y_plot = linear_constrained(x_plot, c)

    # Arrotondamento coerente con l'incertezza
    exponent = int(np.floor(np.log10(abs(c_err))))
    decimals = 1 if exponent == 0 else -exponent

    c_str = f"{round(float(c), decimals):.{max(0, decimals)}f}"

    equation_label = (
        rf"${c_str}(\nu_\mathrm{{m}}-1)$"
    )

else:

    # Legge di potenza con offset:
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

    print("\nFit a legge di potenza con offset:")
    print(f"A = {y0_fit:.6f} +/- {y0_err:.6f}")
    print(f"B = {A_fit:.6e} +/- {A_err:.6e}")
    print(f"p = {b_fit:.6f} +/- {b_err:.6f}")

    
    def get_decimals(error):
        exponent = int(np.floor(np.log10(abs(error))))
        return 1 if exponent == 0 else -exponent

    def format_value(value, decimals):
        return f"{round(float(value), decimals):.{max(0, decimals)}f}"

    # Decimal places consistent with uncertainties
    y0_decimals = get_decimals(y0_err)
    b_decimals = get_decimals(b_err)

    # Two significant digits for B uncertainty if >= 1
    if 1 <= A_err < 200:
        A_decimals = 1 - int(np.floor(np.log10(A_err)))
    else:
        A_decimals = get_decimals(A_err)

    y0_str = format_value(y0_fit, y0_decimals)
    b_str = format_value(b_fit, b_decimals)

    # Coefficient B in readable scientific notation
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
# Grafico
# --------------------------------------------------

# --- 3. Creazione Grafico ---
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

plt.savefig(os.path.join(output_dir, filename_out), dpi=300, bbox_inches="tight")


# -------- Save fit results to TXT --------

"""txt_path = os.path.join(
    output_dir,
    filename_out.replace(".png", ".txt")
)

with open(txt_path, "w") as f:
    f.write(f"Configurazione: {config_data}\n")
    f.write(f"Cartella: {folder_path}\n")
    f.write(f"Numero di punti: {len(xs)}\n")
    f.write(f"Intervallo: {xs.min():.5f} - {xs.max():.5f}\n\n")

    if folder_type == "nu":
        f.write("Fit a legge di potenza con offset:\n")
        f.write(f"A = {y0_fit:.6f} +/- {y0_err:.6f}\n")
        f.write(f"B = {A_fit:.6e} +/- {A_err:.6e}\n")
        f.write(f"p = {b_fit:.6f} +/- {b_err:.6f}\n")

    elif folder_type == "eps":
        f.write("Fit lineare:\n")
        f.write(f"m = {m:.6f} +/- {m_err:.6f}\n")
        f.write(f"q = {q:.6f} +/- {q_err:.6f}\n")
        f.write(
            f"m + q = {sum_mq:.6f} +/- {sum_mq_err:.6f}\n"
        )

print(f"Risultati del fit salvati in: {txt_path}")"""


plt.show()


# %%


# ============================================================
# CONFRONTO FIT LINEARE LIBERO E VINCOLATO (m = -q)
# ============================================================

from scipy.stats import f

if folder_type == "eps":

    # --------------------------------------------------------
    # 1. Fit libero: y = m*nu_m + q
    # --------------------------------------------------------

    coeff_free, cov_free = np.polyfit(xs, ys, 1, cov=True)

    m_free, q_free = coeff_free
    m_err, q_err = np.sqrt(np.diag(cov_free))

    y_free = m_free * xs + q_free
    rss_free = np.sum((ys - y_free)**2)

    # --------------------------------------------------------
    # 2. Fit vincolato: y = C*(1 - nu_m)
    # --------------------------------------------------------

    def linear_constrained(nu, C):
        return C * (1.0 - nu)

    popt_con, pcov_con = curve_fit(
        linear_constrained,
        xs,
        ys
    )

    C = popt_con[0]
    C_err = np.sqrt(pcov_con[0, 0])

    m_con = -C
    q_con = C

    y_con = linear_constrained(xs, C)
    rss_con = np.sum((ys - y_con)**2)

    # --------------------------------------------------------
    # 3. Confronto statistico
    # --------------------------------------------------------

    n = len(xs)

    # Fit libero: 2 parametri
    # Fit vincolato: 1 parametro

    F_stat = ((rss_con - rss_free) / 1) / (rss_free / (n - 2))

    p_value = f.sf(max(F_stat, 0.0), 1, n - 2)

    # --------------------------------------------------------
    # 4. Risultati
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print(f"CONFIGURAZIONE: {config_data.upper()}")
    print("CONFRONTO FIT LINEARE LIBERO / VINCOLATO")
    print("=" * 55)

    print("\nFIT LIBERO:")
    print(f"m = {m_free:.6f} +/- {m_err:.6f}")
    print(f"q = {q_free:.6f} +/- {q_err:.6f}")
    print(f"RSS = {rss_free:.6e}")

    print("\nFIT VINCOLATO (m = -q):")
    print(f"C = {C:.6f} +/- {C_err:.6f}")
    print(f"m = {-C:.6f}")
    print(f"q = {C:.6f}")
    print(f"RSS = {rss_con:.6e}")

    print("\nCONFRONTO:")
    print(f"Rapporto RSS = {rss_con/rss_free:.6f}")
    print(f"Incremento RSS = {(rss_con/rss_free - 1)*100:.3f}%")
    print(f"F = {F_stat:.6f}")
    print(f"p-value = {p_value:.6f}")

    # --------------------------------------------------------
    # 5. Grafico dei due fit
    # --------------------------------------------------------

    x_plot_comp = np.linspace(xs.min(), xs.max(), 300)

    plt.figure(figsize=(9, 5))

    plt.scatter(
        xs, ys,
        color="blue",
        s=70,
        label="Simulation",
        zorder=3
    )

    plt.plot(
        x_plot_comp,
        m_free * x_plot_comp + q_free,
        color="blue",
        linewidth=2.5,
        label="Unconstrained fit"
    )

    plt.plot(
        x_plot_comp,
        linear_constrained(x_plot_comp, C),
        color="red",
        linestyle="--",
        linewidth=2.5,
        label=r"Constrained fit ($m=-q$)"
    )

    plt.xlabel(r"$\nu_m$", fontsize=18)
    plt.ylabel(r"Equilibrium emittance $[10^{-3}]$", fontsize=18)
    plt.title(f"{config_data.upper()} - Linear fit comparison")

    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.show()

else:
    print("Questo confronto richiede folder_type = 'eps'.")

#%%


import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit
from scipy.stats import f as f_dist


# ============================================================
# CONFIGURATION
# ============================================================

# Select the current machine configuration:
# "z", "ww", or "als"
config = config_data.lower()

fixed_exponents = {
    "z": -1.75,
    "ww": -4.5,
    "als": -1.5,
}

# xs: physical modulation strength epsilon [s^-1]
# ys: equilibrium emittance / 1e-3
#
# Both arrays must already be defined by ipac_analysis.py.

xs = np.asarray(xs, dtype=float)
ys = np.asarray(ys, dtype=float)

if xs.ndim != 1 or ys.ndim != 1 or len(xs) != len(ys):
    raise ValueError("xs and ys must be 1D arrays of equal length.")

if np.any(xs <= 0):
    raise ValueError("Power-law fits require xs > 0.")

if len(xs) <= 3:
    raise ValueError("At least four points are required.")

p_fixed = fixed_exponents[config]
n = len(xs)


# ============================================================
# 1. UNCONSTRAINED POWER-LAW FIT
# ============================================================

def power_law(x, A, B, p):
    return A + B * x**p


# Same initialisation and bounds used in the original analysis.
p0 = [
    max(0.0, ys.min() * 0.8),
    max(ys.max() - ys.min(), 1e-6),
    -1.0,
]

bounds = (
    [0.0, 0.0, -15.0],
    [ys.min(), np.inf, -0.1],
)

popt, pcov = curve_fit(
    power_law,
    xs,
    ys,
    p0=p0,
    bounds=bounds,
    maxfev=100000,
)

A_free, B_free, p_free = popt
errors_free = np.sqrt(np.diag(pcov))

residuals_free = ys - power_law(xs, *popt)
rss_free = np.sum(residuals_free**2)


# ============================================================
# 2. PARAMETER CORRELATION MATRIX
# ============================================================

correlation = pcov / np.outer(errors_free, errors_free)

print("\n" + "=" * 60)
print(f"CONFIGURATION: {config.upper()}")
print("=" * 60)

print("\nFREE POWER-LAW FIT")
for name, value, error in zip(
    ["A", "B", "p"], popt, errors_free
):
    print(f"{name:>2} = {value:.8g} +/- {error:.4g}")

print(f"RSS_free = {rss_free:.10g}")

print("\nCORRELATION MATRIX (A, B, p)")
print(np.array2string(correlation, precision=5))

print(f"\nCorrelation B-p = {correlation[1, 2]:+.6f}")


# ============================================================
# 3. FIXED-EXPONENT FIT
# ============================================================


def fit_at_fixed_p(p):
    x0 = np.sqrt(xs.min() * xs.max())

    z = (xs / x0)**p
    X = np.column_stack([np.ones_like(z), z])

    coefficients, _, _, _ = np.linalg.lstsq(
        X, ys, rcond=None
    )

    A, C = coefficients
    B = C / (x0**p)

    residuals = ys - X @ coefficients
    rss = np.sum(residuals**2)

    variance = rss / (len(xs) - 2)

    cov_AC = variance * np.linalg.inv(X.T @ X)

    # Transform covariance from (A, C) to (A, B)
    J = np.diag([1.0, 1.0 / (x0**p)])
    covariance = J @ cov_AC @ J.T

    errors = np.sqrt(np.diag(covariance))

    return A, B, rss, covariance, errors



A_fixed, B_fixed, rss_fixed, cov_fixed, err_fixed = (
    fit_at_fixed_p(p_fixed)
)

rss_increase = 100 * (rss_fixed / rss_free - 1)

# Nested-model F test:
# free model: 3 parameters
# fixed-p model: 2 parameters
F_stat = max(0.0, (rss_fixed - rss_free)) / (
    rss_free / (n - 3)
)

p_value = f_dist.sf(F_stat, 1, n - 3)

print(f"\nFIXED EXPONENT: p = {p_fixed}")
print(f"A = {A_fixed:.8g} +/- {err_fixed[0]:.4g}")
print(f"B = {B_fixed:.8g} +/- {err_fixed[1]:.4g}")
print(f"RSS_fixed = {rss_fixed:.10g}")
print(f"RSS increase = {rss_increase:.3f}%")
print(f"F statistic = {F_stat:.5f}")
print(f"p-value = {p_value:.6f}")


# ============================================================
# 4. PROFILE RSS(p)
# ============================================================

# Profile around the free-fit exponent.
# Increase the interval if the profile is too narrow.
p_grid = np.linspace(
    p_free - 0.8,
    p_free + 0.8,
    500,
)

rss_profile = np.array([
    fit_at_fixed_p(p)[2] for p in p_grid
])

rss_normalized = rss_profile / rss_free

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    p_grid,
    rss_normalized,
    lw=2,
    label=r"$\mathrm{RSS}(p)/\mathrm{RSS}_{\mathrm{free}}$",
)

ax.axvline(
    p_free,
    color="black",
    linestyle="--",
    label=fr"Free fit: $p={p_free:.3f}$",
)

ax.axvline(
    p_fixed,
    color="tab:red",
    linestyle=":",
    label=fr"Fixed exponent: $p={p_fixed}$",
)

ax.scatter(
    [p_fixed],
    [rss_fixed / rss_free],
    color="tab:red",
    zorder=5,
)

ax.set_xlabel(r"Exponent $p$")
ax.set_ylabel(
    r"$\mathrm{RSS}(p)/\mathrm{RSS}_{\mathrm{free}}$"
)

ax.set_title(f"{config.upper()}: exponent sensitivity")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

fig.savefig(
    f"rss_profile_{config}.pdf",
    bbox_inches="tight",
)

plt.show()


# ============================================================
# 5. COMPARISON OF FREE AND FIXED FITS
# ============================================================

x_plot = np.linspace(xs.min(), xs.max(), 400)

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.scatter(
    xs,
    ys,
    color="black",
    s=25,
    label="Simulation data",
)

ax.plot(
    x_plot,
    power_law(x_plot, *popt),
    lw=2,
    label="Free exponent",
)

ax.plot(
    x_plot,
    power_law(x_plot, A_fixed, B_fixed, p_fixed),
    lw=2,
    linestyle="--",
    label=fr"Fixed exponent: $p={p_fixed}$",
)

ax.set_xlabel(r"Modulation strength $\varepsilon$ [s$^{-1}$]")
ax.set_ylabel(r"$\varepsilon_{\mathrm{eq}}/10^{-3}$")

ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()

fig.savefig(
    f"power_fit_comparison_{config}.pdf",
    bbox_inches="tight",
)

plt.show()
