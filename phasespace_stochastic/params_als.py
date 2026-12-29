import numpy as np
import yaml
import os

class Params:
    def __init__(self, config_path="params.yaml"):
        modulation = os.environ.get("MODULATION")
        thermal_bath = os.environ.get("THERMAL_BATH")

        # ------------ machine ----------------
        
        self.E_s = 1.5e9
        self.mc2 = 0.511e6
        self.gamma = self.E_s / self.mc2
        
        self.full_radius = 31.32
        self.h = 328
        self.C_gamma = 8.85e-5    # m * GeV^-3
        self.omega_rev = 2 * np.pi * 1.52e6
        self.V = 1.5e6
        self.radius = 4.01
        self.gamma_transition = 26.44
        self.momentum_compaction = 1 / self.gamma_transition**2
        self.damping_part_number = self.momentum_compaction * self.full_radius / self.radius
        self.eta = 1/self.gamma_transition**2 - 1/self.gamma**2
        self.U_0 = self.C_gamma * (1e-9)**3 * self.E_s**4 / self.radius
        self.T_rev = 2 * np.pi / self.omega_rev        

        # -------------- model -----------------
        if thermal_bath == "no":
            self.damp_rate = 0
        else:
            self.damp_rate = self.U_0 / (2 * self.T_rev * self.E_s) * (2 + self.damping_part_number)

        self.beta = np.sqrt(1 - 1/self.gamma**2)
            
        self.phi_0 = 0.0
        self.e = 1
        self.lambd = np.sqrt(self.h * self.eta * self.omega_rev)
        self.omega_s = self.omega_rev * np.sqrt(self.e * self.h * self.V * self.eta / (2 * np.pi * self.E_s * self.beta**2))
        self.A = self.omega_s / self.lambd
        self.Cq = 3.83e-13
        self.D = self.gamma / self.beta**3 * np.sqrt(4 * self.damp_rate * self.Cq/ ((2 + self.damping_part_number) * self.radius))
        self.temperature = (self.gamma**2 * self.h * self.eta * self.omega_rev * self.Cq / ((2 + self.damping_part_number) * self.beta**4 * self.radius))
        
        # -------------- YAML ------------------

        with open(config_path) as f:
            config = yaml.safe_load(f)
        self.epsilon = config["epsilon"]
        self.nu_m = config["nu_m"]

        # ------------- variables -----------------
        
        if modulation == "no":
            self.a = 0
        else:
            self.a = self.epsilon / self.nu_m

        self.N = 100

        self.omega_m = self.nu_m * self.omega_s
        self.T_s = 2 * np.pi / self.omega_s
        self.dt = self.T_s / self.N
        self.T_mod = 2 * np.pi / self.omega_m

        self.steps = int(round(self.T_mod / self.dt))

        if self.damp_rate > 0:
            self.tau_d = self.beta**2 / self.damp_rate
            self.N_turn = int(np.ceil(
                5 * self.tau_d / (self.steps * self.dt)
            ))

        else:
            self.tau_d = np.inf
            self.N_turn = 250

        self.n_steps = self.steps * self.N_turn
        self.t = 0.0
