#%%

import numpy as np
import params_fcc_ww as par

params = par.Params()

list_vals = np.linspace(0.0375, 0.07, 20)

print(list_vals)
print(list_vals * params.omega_s)

# 0.01 - 0.07  ALS
# WW

last_idx = 8

u_new = (list_vals[:last_idx] + list_vals[1:last_idx + 1]) / 2

print(u_new)

# %%
