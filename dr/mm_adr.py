import numpy as np
import os
from stable_baselines3.common.callbacks import BaseCallback
from scipy.stats import truncnorm

from dr.base import DRController
class MMAutomaticDRController(DRController):
    def __init__(self, config=None):
        super().__init__(config)

        self.mass_indices = {
            "thigh": 1,
            "leg": 2,
            "foot": 3,
        }
        self.index_to_mass = { idx: part for part, idx in self.mass_indices.items() }

        self.nominal_masses = None

        # Curriculum parameters
        self.expansion_rate = config.auto_dr_expansion_rate  # e.g., 0.05
        self.expand_every = config.auto_dr_expand_every      # steps or rollouts
        self.performance_threshold_up = config.auto_dr_threshold_up
        self.performance_threshold_down = config.auto_dr_threshold_down

        self.current_bounds = {}  # Will be set after nominal masses loaded
        self.step_counter = 0
        self.eval_scores = []

        # Logging
        self.log_path = config.log_dir

    def set_nominal_masses(self, masses):
        self.nominal_masses = np.array(masses)
        for part, idx in self.mass_indices.items():
            self.current_bounds[part] = [1-self.expansion_rate, 1+self.expansion_rate]  # Start with ±5% by default

        msg = f"[AutoDR] Initializing bounds for Automatic Domain Randomization: bounds={self.current_bounds}\n"
        boundaries_log_path = os.path.join(self.log_path, "adr_boundaries.txt")
        with open(boundaries_log_path, 'a') as f:
            f.write(msg)

    def sample_parameters(self):        
        if self.nominal_masses is None:
            raise ValueError("set_nominal_masses must be called first")
        
        delta = 0.1 #offset pick
        sigma_offset = 0.05 #std pick

        new_masses = self.nominal_masses.copy()
        for part, idx in self.mass_indices.items():
            low_pct, high_pct = self.current_bounds[part]
            nominal = self.nominal_masses[idx]

            m1 = nominal * (1-delta)
            m2 = nominal * (1+delta)

            mu = m1 if np.random.rand() < 0.5 else m2

            low_bound = nominal * low_pct
            high_bound = nominal * high_pct
            sigma = nominal * sigma_offset

            a = (low_bound - mu) / sigma
            b = (high_bound - mu) / sigma
            new_masses[idx] = truncnorm.rvs(a, b, loc=mu, scale=sigma)

        boundary_mass_idx = np.random.randint(1, 4)
        boundary_mass_part = self.index_to_mass[boundary_mass_idx]
        nominal = self.nominal_masses[boundary_mass_idx]
        bound_pct = self.current_bounds[boundary_mass_part][np.random.randint(0, 2)]
        new_masses[boundary_mass_idx] = nominal * bound_pct

        samples_log_path = os.path.join(self.log_path, "adr_samples.txt")
        with open(samples_log_path, 'a') as f:
            f.write(f"{self.nominal_masses} - {new_masses}\n")
            
        return new_masses

    def update(self, reward):
        """Call this after each rollout to collect performance feedback"""
        self.eval_scores.append(reward)
        self.step_counter += 1
        updated = False

        if self.step_counter % self.expand_every != 0:
            return

        avg_score = np.mean(self.eval_scores[-self.expand_every:])
        if avg_score >= self.performance_threshold_up:
            for part in self.current_bounds:
                self.current_bounds[part][0] -= min(self.expansion_rate, self.current_bounds[part][0])
                self.current_bounds[part][1] += self.expansion_rate
            msg = f"[AutoDR] Expanded bounds at step {self.step_counter}: avg_score={avg_score:.2f}, bounds={self.current_bounds}\n"
            boundaries_log_path = os.path.join(self.log_path, "adr_boundaries.txt")
            with open(boundaries_log_path, 'a') as f:
                f.write(msg)
        elif avg_score < self.performance_threshold_down:
            for part in self.current_bounds:
                if self.current_bounds[part][1] - self.current_bounds[part][0] > 3*self.expansion_rate:
                    self.current_bounds[part][0] += self.expansion_rate
                    self.current_bounds[part][1] -= self.expansion_rate
                    updated = True

            if updated:
                msg = f"[AutoDR] Shrinked bounds at step {self.step_counter}: avg_score={avg_score:.2f}, bounds={self.current_bounds}\n"
                boundaries_log_path = os.path.join(self.log_path, "adr_boundaries.txt")
                with open(boundaries_log_path, 'a') as f:
                    f.write(msg)

class AutomaticDRCallback(BaseCallback):
    def __init__(self, dr_controller, verbose=0):
        super().__init__(verbose)
        self.dr_controller = dr_controller

    def _on_step(self):
        if self.n_calls % 2048 == 0:
            self.dr_controller.update(self.model.ep_info_buffer[-1]['r'])
        return super()._on_step()