class DRController:
    def __init__(self, config):
        self.config = config

    def sample_parameters(self):
        """Return a list of new masses for [thigh, leg, foot]."""
        raise NotImplementedError

    def update(self, **kwargs):
        """Optional: use training feedback to adapt the distribution."""
        pass