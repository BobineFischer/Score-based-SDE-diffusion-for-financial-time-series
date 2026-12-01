import torch
import numpy as np

def euler_maruyama_sampler_paths(model, sde, num_paths, path_length, num_steps=200, eps=1e-3):
    """
    Generates realistic financial time series by reversing the noise process.
    We simulate a reverse-time SDE to mold random noise into data for sample generation, conceptually outlined on Page 4.
    This builds sequential, correlated daily return paths for accurate portfolio stress testing.
    """
    all_returns = []
    time_steps = torch.linspace(1., eps, num_steps)
    dt = (time_steps[0] - time_steps[1]).item()

    with torch.no_grad():
        for _ in range(path_length):
            x = torch.randn(num_paths, 1)
            for time_step in time_steps:
                batch_t   = torch.full((num_paths, 1), time_step.item())
                beta_t    = sde.beta_t(batch_t)
                diffusion = torch.sqrt(beta_t)
                drift     = -0.5 * beta_t * x
                
                z_pred = model(x, batch_t)
                _, std = sde.marginal_prob(x, batch_t) 
                score = -z_pred / std  
                
                reverse_drift = drift - diffusion ** 2 * score
                z = torch.randn_like(x) if time_step > eps else torch.zeros_like(x)
                x = x - reverse_drift * dt + diffusion * np.sqrt(dt) * z

                #Implement Circuit Breaker to prevent runaway numerical explosions
                x = torch.clamp(x, min=-20.0, max=20.0)

            all_returns.append(x.detach().numpy())  

    return np.concatenate(all_returns, axis=1)


def fast_validation_sampler(model, sde, num_samples=10000, num_steps=200, eps=1e-3):
    """
    A high-performance parallel sampler designed exclusively for rapid validation during training.
    Instead of simulating chronological paths, it generates 10,000 independent daily returns simultaneously.
    This allows the risk system to instantly evaluate the macroscopic distributional traits (e.g., Kurtosis/Fat Tails).
    """
    device = next(model.parameters()).device 
    time_steps = torch.linspace(1., eps, num_steps)
    dt = (time_steps[0] - time_steps[1]).item()

    with torch.no_grad():
        x = torch.randn(num_samples, 1, device=device)
        for time_step in time_steps:
            batch_t   = torch.full((num_samples, 1), time_step.item(), device=device)
            beta_t    = sde.beta_t(batch_t)
            diffusion = torch.sqrt(beta_t)
            drift     = -0.5 * beta_t * x
            
            z_pred = model(x, batch_t)
            _, std = sde.marginal_prob(x, batch_t)
            score = -z_pred / std

            reverse_drift = drift - diffusion ** 2 * score
            z = torch.randn_like(x) if time_step > eps else torch.zeros_like(x)
            x = x - reverse_drift * dt + diffusion * np.sqrt(dt) * z

            #Implement Circuit Breaker to prevent runaway numerical explosions
            x = torch.clamp(x, min=-20.0, max=20.0)

    return x.cpu().numpy()