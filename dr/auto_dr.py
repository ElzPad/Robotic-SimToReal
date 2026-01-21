from dr.base import DRController
import numpy as np

class AutomaticDRController(DRController):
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

    def set_nominal_masses(self, masses):
        self.nominal_masses = np.array(masses)
        for part, idx in self.mass_indices.items():
            self.current_bounds[part] = [0.05, 0.05]  # Start with ±5% by default

    def sample_parameters(self):
        if self.nominal_masses is None:
            raise ValueError("set_nominal_masses must be called first")

        new_masses = self.nominal_masses.copy()
        for part, idx in self.mass_indices.items():
            low_pct, high_pct = self.current_bounds[part]
            nominal = self.nominal_masses[idx]
            low = nominal * low_pct
            high = nominal * high_pct
            new_masses[idx] = np.random.uniform(low, high)

        boundary_mass_idx = np.random.randint(1,4)
        boundary_mass_part = self.index_to_mass[boundary_mass_idx]
        new_masses[boundary_mass_idx] = self.current_bounds[boundary_mass_part][np.random.randint(0,2)]
        return new_masses

    def update(self, reward):
        """Call this after each rollout to collect performance feedback"""
        self.eval_scores.append(reward)
        self.step_counter += 1

        if self.step_counter % self.expand_every != 0:
            return

        avg_score = np.mean(self.eval_scores[-self.expand_every:])
        if avg_score >= self.performance_threshold_up:
            for part in self.current_bounds:
                self.current_bounds[part][0] -= max(self.expansion_rate, 0)
                self.current_bounds[part][1] += self.expansion_rate
            print(f"[AutoDR] Expanded bounds: {self.current_bounds}")
        elif avg_score < self.performance_threshold_down:
            for part in self.current_bounds:
                if self.current_bounds[part][1] - self.current_bounds[part][0] > 2*self.expansion_rate:
                    self.current_bounds[part][0] += self.expansion_rate
                    self.current_bounds[part][1] -= self.expansion_rate
            print(f"[AutoDR] Shrinked bounds: {self.current_bounds}")
