import gymnasium as gym

class DomainRandomizationWrapper(gym.Wrapper):
    def __init__(self, env, dr_controller):
        super().__init__(env)
        self.dr = dr_controller
        self.first_reset = True

    def reset(self, **kwargs):
        if self.first_reset:
            self.dr.set_nominal_masses(self.env.unwrapped.model.body_mass[1:])
            self.first_reset = False
        
        params = self.dr.sample_parameters()
        if params is not None:
            self.env.unwrapped.set_parameters(params)
        return self.env.reset(**kwargs)