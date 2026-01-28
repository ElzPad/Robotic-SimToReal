import numpy as np
import os
from stable_baselines3.common.callbacks import BaseCallback
from scipy.stats import truncnorm

from dr.base import DRController
class GaussAutomaticDRController(DRController):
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

        # Model checkpoint tracking
        self.pending_save = False  # Flag to signal callback to save model
        self.expansion_count = 0   # Track number of expansions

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

        new_masses = self.nominal_masses.copy()
        for part, idx in self.mass_indices.items():
            low_pct, high_pct = self.current_bounds[part]
            nominal = self.nominal_masses[idx]
            low = nominal * low_pct
            high = nominal * high_pct

            sigma = (high - low) / 6  # 99.7% within [low, high]
            if sigma == 0: sigma = 1e-6  # prevent zero std

            a_bound = (low - nominal) / sigma
            b_bound = (high - nominal) / sigma

            new_masses[idx] = truncnorm.rvs(a_bound, b_bound, loc=nominal, scale=sigma)

        samples_log_path = os.path.join(self.log_path, "adr_samples.txt")
        with open(samples_log_path, 'a') as f:
            f.write(f"{new_masses}\n")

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
            # Signal to save model BEFORE expanding (captures best performance at current difficulty)
            self.pending_save = True
            self.expansion_count += 1
            
            for part in self.current_bounds:
                self.current_bounds[part][0] -= min(self.expansion_rate, self.current_bounds[part][0])
                self.current_bounds[part][1] += self.expansion_rate
            msg = f"[GaussADR] Expanded bounds at step {self.step_counter}: avg_score={avg_score:.2f}, bounds={self.current_bounds}\n"
            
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
                msg = f"[GaussADR] Shrinked bounds at step {self.step_counter}: avg_score={avg_score:.2f}, bounds={self.current_bounds}\n"
                
                boundaries_log_path = os.path.join(self.log_path, "adr_boundaries.txt")
                with open(boundaries_log_path, 'a') as f:
                    f.write(msg)

class GaussADRCallback(BaseCallback):
    def __init__(self, dr_controller, save_on_expand=True, verbose=0):
        super().__init__(verbose)
        self.dr_controller = dr_controller
        self.save_on_expand = save_on_expand

    def _on_step(self):
        if self.n_calls % 2048 == 0 and len(self.model.ep_info_buffer) > 0:
            # Check if we need to save before updating (which may trigger expansion)
            if self.save_on_expand and self.dr_controller.pending_save:
                self._save_checkpoint()
                self.dr_controller.pending_save = False
            
            self.dr_controller.update(self.model.ep_info_buffer[-1]['r'])
        return True

    def _save_checkpoint(self):
        """Save model checkpoint before bounds expansion."""
        checkpoint_path = os.path.join(
            self.dr_controller.log_path,
            f"checkpoint_expand_{self.dr_controller.expansion_count}.zip"
        )
        self.model.save(checkpoint_path)
        print(f"[GaussADR] Saved checkpoint before expansion: {checkpoint_path}")
        
        # Also log the checkpoint
        boundaries_log_path = os.path.join(self.dr_controller.log_path, "adr_boundaries.txt")
        with open(boundaries_log_path, 'a') as f:
            f.write(f"[GaussADR] Checkpoint saved: {checkpoint_path}\n")


# Alias for backwards compatibility
AutomaticDRCallback = GaussADRCallback