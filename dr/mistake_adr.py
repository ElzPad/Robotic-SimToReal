import numpy as np
import os
from stable_baselines3.common.callbacks import BaseCallback

from dr.base import DRController


class MistakeADRController(DRController):
    """
    Automatic Domain Randomization that samples parameters inversely proportional
    to past performance. Parameters that led to worse performance are sampled
    more frequently, encouraging the agent to improve on its weaknesses.
    """

    def __init__(self, config=None):
        super().__init__(config)

        self.mass_indices = {
            "thigh": 1,
            "leg": 2,
            "foot": 3,
        }
        self.index_to_mass = {idx: part for part, idx in self.mass_indices.items()}

        self.nominal_masses = None

        # Curriculum parameters
        self.expansion_rate = config.auto_dr_expansion_rate  # e.g., 0.05
        self.expand_every = config.auto_dr_expand_every      # steps or rollouts
        self.performance_threshold_up = config.auto_dr_threshold_up
        self.performance_threshold_down = config.auto_dr_threshold_down

        self.current_bounds = {}  # Will be set after nominal masses loaded
        self.step_counter = 0
        self.eval_scores = []

        # Mistake-based sampling parameters
        self.n_bins = getattr(config, 'mistake_adr_n_bins', 10)  # Number of bins per parameter
        self.temperature = getattr(config, 'mistake_adr_temperature', 1.0)  # Softmax temperature
        self.min_samples_per_bin = getattr(config, 'mistake_adr_min_samples', 5)  # Min samples before using performance
        
        # Performance tracking per bin for each body part
        self.bin_rewards = {}  # {part: [list of (reward, count) per bin]}
        self.last_sampled_bins = {}  # Track which bin was sampled last for each part
        self.last_sampled_masses = None  # Track the last sampled masses for update

        # Logging
        self.log_path = config.log_dir

        # Model checkpoint tracking
        self.pending_save = False  # Flag to signal callback to save model
        self.expansion_count = 0   # Track number of expansions

    def set_nominal_masses(self, masses):
        self.nominal_masses = np.array(masses)
        for part, idx in self.mass_indices.items():
            self.current_bounds[part] = [1 - self.expansion_rate, 1 + self.expansion_rate]
            # Initialize bin tracking: each bin stores (sum_rewards, count)
            self.bin_rewards[part] = [[0.0, 0] for _ in range(self.n_bins)]
            self.last_sampled_bins[part] = None

        msg = f"[MistakeADR] Initializing bounds: bounds={self.current_bounds}, n_bins={self.n_bins}\n"
        boundaries_log_path = os.path.join(self.log_path, "adr_boundaries.txt")
        with open(boundaries_log_path, 'a') as f:
            f.write(msg)

    def _get_bin_probabilities(self, part):
        """
        Compute sampling probabilities for each bin, inversely proportional to performance.
        Bins with worse average performance get higher probability.
        """
        bin_data = self.bin_rewards[part]
        avg_rewards = []
        
        for sum_r, count in bin_data:
            if count >= self.min_samples_per_bin:
                avg_rewards.append(sum_r / count)
            else:
                avg_rewards.append(None)  # Not enough samples
        
        # If no bins have enough samples, use uniform distribution
        if all(r is None for r in avg_rewards):
            return np.ones(self.n_bins) / self.n_bins
        
        # Replace None with the max reward (so they get low priority initially)
        max_reward = max(r for r in avg_rewards if r is not None)
        avg_rewards = [r if r is not None else max_reward for r in avg_rewards]
        
        # Convert to "mistake scores" (higher = worse performance = more sampling)
        # We invert: mistake_score = max_reward - avg_reward + epsilon
        avg_rewards = np.array(avg_rewards)
        mistake_scores = max_reward - avg_rewards + 1e-6
        
        # Apply softmax with temperature to get probabilities
        scaled = mistake_scores / self.temperature
        exp_scores = np.exp(scaled - np.max(scaled))  # Subtract max for numerical stability
        probabilities = exp_scores / exp_scores.sum()
        
        return probabilities

    def _sample_from_bin(self, part, bin_idx):
        """Sample a mass value uniformly from within a specific bin."""
        low_pct, high_pct = self.current_bounds[part]
        bin_width = (high_pct - low_pct) / self.n_bins
        bin_low = low_pct + bin_idx * bin_width
        bin_high = bin_low + bin_width
        
        nominal = self.nominal_masses[self.mass_indices[part]]
        return np.random.uniform(nominal * bin_low, nominal * bin_high)

    def _get_bin_index(self, part, mass_value):
        """Get the bin index for a given mass value."""
        low_pct, high_pct = self.current_bounds[part]
        nominal = self.nominal_masses[self.mass_indices[part]]
        pct = mass_value / nominal
        
        # Clamp to bounds
        pct = np.clip(pct, low_pct, high_pct - 1e-9)
        
        bin_width = (high_pct - low_pct) / self.n_bins
        bin_idx = int((pct - low_pct) / bin_width)
        return min(bin_idx, self.n_bins - 1)

    def sample_parameters(self):
        if self.nominal_masses is None:
            raise ValueError("set_nominal_masses must be called first")

        new_masses = self.nominal_masses.copy()
        
        for part, idx in self.mass_indices.items():
            # Get sampling probabilities based on past performance
            probs = self._get_bin_probabilities(part)
            
            # Sample a bin according to probabilities
            bin_idx = np.random.choice(self.n_bins, p=probs)
            self.last_sampled_bins[part] = bin_idx
            
            # Sample a value from within that bin
            new_masses[idx] = self._sample_from_bin(part, bin_idx)

        self.last_sampled_masses = new_masses.copy()

        samples_log_path = os.path.join(self.log_path, "adr_samples.txt")
        with open(samples_log_path, 'a') as f:
            f.write(f"{new_masses}\n")

        return new_masses

    def update(self, reward):
        """
        Call this after each rollout to collect performance feedback.
        Updates bin statistics and adapts bounds based on overall performance.
        """
        self.eval_scores.append(reward)
        self.step_counter += 1

        # Update bin statistics for the last sampled parameters
        if self.last_sampled_masses is not None:
            for part, idx in self.mass_indices.items():
                bin_idx = self.last_sampled_bins.get(part)
                if bin_idx is not None:
                    self.bin_rewards[part][bin_idx][0] += reward
                    self.bin_rewards[part][bin_idx][1] += 1

        if self.step_counter % self.expand_every != 0:
            return

        avg_score = np.mean(self.eval_scores[-self.expand_every:])
        updated = False

        if avg_score >= self.performance_threshold_up:
            # Signal to save model BEFORE expanding (captures best performance at current difficulty)
            self.pending_save = True
            self.expansion_count += 1
            
            for part in self.current_bounds:
                self.current_bounds[part][0] -= min(self.expansion_rate, self.current_bounds[part][0])
                self.current_bounds[part][1] += self.expansion_rate
            # Reset bin statistics when bounds change
            self._reset_bin_statistics()
            
            msg = f"[MistakeADR] Expanded bounds at step {self.step_counter}: avg_score={avg_score:.2f}, bounds={self.current_bounds}\n"
            boundaries_log_path = os.path.join(self.log_path, "adr_boundaries.txt")
            with open(boundaries_log_path, 'a') as f:
                f.write(msg)

        elif avg_score < self.performance_threshold_down:
            for part in self.current_bounds:
                if self.current_bounds[part][1] - self.current_bounds[part][0] > 3 * self.expansion_rate:
                    self.current_bounds[part][0] += self.expansion_rate
                    self.current_bounds[part][1] -= self.expansion_rate
                    updated = True

            if updated:
                # Reset bin statistics when bounds change
                self._reset_bin_statistics()
                
                msg = f"[MistakeADR] Shrinked bounds at step {self.step_counter}: avg_score={avg_score:.2f}, bounds={self.current_bounds}\n"
                boundaries_log_path = os.path.join(self.log_path, "adr_boundaries.txt")
                with open(boundaries_log_path, 'a') as f:
                    f.write(msg)

        # Log bin statistics periodically
        if self.step_counter % (self.expand_every * 5) == 0:
            self._log_bin_statistics()

    def _reset_bin_statistics(self):
        """Reset bin statistics when bounds change."""
        for part in self.mass_indices.keys():
            self.bin_rewards[part] = [[0.0, 0] for _ in range(self.n_bins)]

    def _log_bin_statistics(self):
        """Log current bin statistics for debugging."""
        stats_log_path = os.path.join(self.log_path, "mistake_adr_bins.txt")
        with open(stats_log_path, 'a') as f:
            f.write(f"\n[Step {self.step_counter}] Bin Statistics:\n")
            for part in self.mass_indices.keys():
                probs = self._get_bin_probabilities(part)
                avg_rewards = []
                for sum_r, count in self.bin_rewards[part]:
                    if count > 0:
                        avg_rewards.append(f"{sum_r/count:.1f}({count})")
                    else:
                        avg_rewards.append("N/A")
                f.write(f"  {part}: probs={np.round(probs, 3).tolist()}, avg_rewards={avg_rewards}\n")


class MistakeADRCallback(BaseCallback):
    """Callback to update MistakeADR controller during training and save checkpoints."""
    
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
        print(f"[MistakeADR] Saved checkpoint before expansion: {checkpoint_path}")
        
        # Also log the checkpoint
        boundaries_log_path = os.path.join(self.dr_controller.log_path, "adr_boundaries.txt")
        with open(boundaries_log_path, 'a') as f:
            f.write(f"[MistakeADR] Checkpoint saved: {checkpoint_path}\n")
