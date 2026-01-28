from dr.base import DRController
import numpy as np
import os

class UniformDRController(DRController):
    def __init__(self, config=None):
        super().__init__(config)

        self.mass_bounds = config.uniform_dr_mass_bounds

        self.mass_indices = {
            "thigh": 1,
            "leg": 2,
            "foot": 3,
        }

        self.nominal_masses = None

        # Logging
        self.log_path = config.log_dir

    def sample_parameters(self):
        if self.nominal_masses is None:
            raise ValueError("Call set_nominal_masses(...) first.")

        new_masses = self.nominal_masses.copy()

        for part, idx in self.mass_indices.items():
            nominal = self.nominal_masses[idx]
            low_pct, high_pct = self.mass_bounds[part]
            low = nominal * low_pct
            high = nominal * high_pct
            new_masses[idx] = np.random.uniform(low, high)

        samples_log_path = os.path.join(self.log_path, "udr_samples.txt")
        with open(samples_log_path, 'a') as f:
            f.write(f"{self.nominal_masses} - {new_masses}\n")

        return new_masses

    def set_nominal_masses(self, masses):
        self.nominal_masses = np.array(masses)
