"""
Exponential Moving Average helper for model parameters.
"""
import torch


class EMAHelper:
    """
    Maintains an exponential moving average of model parameters.
    Usage:
        ema = EMAHelper(model, decay=0.9999)
        # During training:
        ema.update()
        # For inference:
        ema.apply_shadow()  # swap in EMA weights
        # ... do inference ...
        ema.restore()       # swap back training weights
    """
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + \
                                    (1.0 - self.decay) * param.data

    def apply_shadow(self):
        """Replace model params with EMA params."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        """Restore original model params."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

    def state_dict(self):
        return {
            'shadow': self.shadow,
            'decay': self.decay,
        }

    def load_state_dict(self, state_dict):
        self.shadow = state_dict['shadow']
        self.decay = state_dict['decay']
