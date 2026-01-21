from .base import DRController

class NoDRController(DRController):
    def __init__(self, config):
        super().__init__(config)

    def set_nominal_masses(self, masses):
        self.nominal_masses = masses

    def sample_parameters(self):
        if self.nominal_masses is None:
            raise RuntimeError("NoDRController: set_nominal_masses must be called before sampling.")
        return self.nominal_masses  # Unchanged