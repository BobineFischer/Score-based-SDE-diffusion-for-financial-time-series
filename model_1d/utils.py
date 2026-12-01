import torch
import numpy as np

def build_real_dataset(n_samples=50_000, df=4, mu=0.0003, sigma=0.010, seed=42):
    """
    Constructs a proxy empirical dataset mirroring realistic equity returns.
    Utilizes a Student-t distribution (df=4) to ensure the presence of 'fat tails' (extreme market events).
    """
    rng = np.random.default_rng(seed)
    t_samples = rng.standard_t(df=df, size=n_samples)
    returns = mu + sigma * t_samples
    return returns.astype(np.float32)

def loss_fn(model, sde, x, eps=1e-5):
    """
    Computes the loss required to train the score-based model.
    The objective is to accurately estimate these scores with neural networks, establishing the core training mechanic described on Page 1.
    """
    random_t = torch.rand(x.shape[0], device=x.device).unsqueeze(-1) * (1. - eps) + eps
    z = torch.randn_like(x)  
    mean, std = sde.marginal_prob(x, random_t)
    perturbed_x = mean + std * z
    z_pred = model(perturbed_x, random_t)
    loss = torch.mean(torch.sum((z_pred - z) ** 2, dim=1))
    return loss

class EMA:
    """
    Maintains a smoothed, exponential moving average of the neural network's weights.
    The exponential moving average (EMA) rate has a significant impact on performance, as empirically proven on Page 26.
    This acts as a 'Risk Director', filtering out erratic daily training fluctuations to provide a highly stable model for final generation.
    """
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        self.original = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name].sub_((1.0 - self.decay) * (self.shadow[name] - param.data))

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.original[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.original[name])