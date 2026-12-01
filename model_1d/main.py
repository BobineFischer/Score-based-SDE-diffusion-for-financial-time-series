import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.optim as optim
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# --- Import our custom modules ---
from sde import VPSDE
from models import ScoreNet
from samplers import euler_maruyama_sampler_paths, fast_validation_sampler
from utils import build_real_dataset, loss_fn, EMA

if __name__ == "__main__":
    DAILY_SIGMA = 0.010
    DAILY_MU    = 0.0003
    DF          = 4

    print("Step 1: Building fixed empirical dataset...")
    historical_returns = build_real_dataset(n_samples=50_000, df=DF, mu=DAILY_MU, sigma=DAILY_SIGMA)
    
    data_mu = np.mean(historical_returns)
    data_sigma = np.std(historical_returns)
    normalized_returns = (historical_returns - data_mu) / data_sigma
    
    dataset_tensor = torch.tensor(normalized_returns).unsqueeze(-1)
    dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(dataset_tensor), batch_size=512, shuffle=True
    )

    sde       = VPSDE()
    model     = ScoreNet(input_dim=1, hidden_dim=256, time_embed_dim=64)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    ema       = EMA(model, decay=0.99)

    real_kurtosis = stats.kurtosis(historical_returns.flatten(), fisher=True)

    print("Step 2: Training score network on fixed empirical dataset...")
    epochs = 100
    best_kurt_error = float('inf')
    patience = 3                    
    patience_counter = 0            
    best_model_path = "best_sde_ema_weights.pth" 

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (x_batch,) in dataloader:
            optimizer.zero_grad()
            loss = loss_fn(model, sde, x_batch)
            loss.backward()
            optimizer.step()
            
            ema.update(model)
            epoch_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Avg Loss: {epoch_loss/len(dataloader):.4f}")
                
        if (epoch + 1) % 10 == 0:
            print(f"\n  >>> [Epoch {epoch+1} performance check] <<<")
            ema.apply_shadow(model)
            model.eval() 
            
            with torch.no_grad():
                sde_flat_norm = fast_validation_sampler(model, sde, num_samples=10000, num_steps=200)
                sde_flat_real = sde_flat_norm * data_sigma + data_mu

                w_dist = stats.wasserstein_distance(historical_returns.flatten(), sde_flat_real.flatten())
                sde_kurt = stats.kurtosis(sde_flat_real.flatten(), fisher=True)

                print(f"      wasserstein distance: {w_dist:.6f}")
                print(f"      kurtosis:   {sde_kurt:.2f} (our ultimate goal is: {real_kurtosis:.2f})")
                
                current_error = abs(sde_kurt - real_kurtosis)

                if epoch < 30:
                    print(f"      [Burn-in phase] Model is too young to trust. Skipping early stopping checks.")
                
                elif sde_kurt > real_kurtosis:
                    print(f"\n  the generated kurtosis ({sde_kurt:.2f}) has exceeded the real upper bound ({real_kurtosis:.2f})!")
                    print(f"      to prevent generating extreme and implausible black swans, training will be terminated immediately!")
                    model.train()
                    ema.restore(model)
                    break
                    
                elif current_error < best_kurt_error:
                    best_kurt_error = current_error
                    patience_counter = 0 
                    torch.save(model.state_dict(), best_model_path) 
                    print(f"      Optimal weights automatically saved.")
                    
                else:
                    patience_counter += 1
                    print(f"      tail behavior starting to deviate from optimal state. Patience warning: {patience_counter}/{patience}")
                    if patience_counter >= patience:
                        print(f"\n  hit Early Stopping, the model has overfitted or stagnated, terminating training at Epoch {epoch+1}.")
                        model.train()
                        ema.restore(model)
                        break 
                        
            print("  " + "="*35 + "\n")    
            model.train()
            ema.restore(model)

    print("Step 3: Generating correlated paths...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    total_paths   = 500
    display_paths = 10
    L             = 252

    sde_returns_matrix_norm = euler_maruyama_sampler_paths(
        model, sde, num_paths=total_paths, path_length=L, num_steps=200
    )

    sde_returns_matrix = sde_returns_matrix_norm * data_sigma + data_mu
    sde_paths      = np.cumsum(sde_returns_matrix, axis=1)
    sde_daily_flat = sde_returns_matrix.flatten()

    # --- Fair baselines for comparison ---
    fair_mu    = np.mean(historical_returns)
    fair_sigma = np.std(historical_returns)
    mc_gauss       = np.random.normal(fair_mu, fair_sigma, (total_paths, L))
    paths_gauss    = np.cumsum(mc_gauss, axis=1)
    t_scale        = fair_sigma * np.sqrt((DF - 2) / DF)
    mc_t           = fair_mu + t_scale * np.random.standard_t(DF, size=(total_paths, L))
    paths_t        = np.cumsum(mc_t, axis=1)

    print("\n" + "="*40)
    print("SDE MODEL STATISTICAL VALIDATION")
    print("="*40)
    print(f"(Wasserstein Dist): {stats.wasserstein_distance(historical_returns.flatten(), sde_daily_flat):.6f}")
    print(f"(Real Kurtosis):  {stats.kurtosis(historical_returns.flatten(), fisher=True):.2f}")
    print(f"(SDE Kurtosis):   {stats.kurtosis(sde_daily_flat, fisher=True):.2f}")
    print(f"(Real Skewness):  {stats.skew(historical_returns.flatten()):.4f}")
    print(f"(SDE Skewness):   {stats.skew(sde_daily_flat):.4f}")
    print("="*40)

    # --- Visual Dashboard Rendering ---
    print("Step 4: Rendering dashboard...")
    fig    = plt.figure(figsize=(16, 11))
    gs     = gridspec.GridSpec(3, 2, width_ratios=[6, 1], wspace=0.08, hspace=0.40)
    y_lim  = 0.06
    y_vals = np.linspace(-y_lim, y_lim, 500)

    def add_density_panel(ax, returns_flat, color, label=None):
        ax.hist(returns_flat, bins=100, density=True, orientation='horizontal', alpha=0.6, color=color, label=label)
        ax.plot(stats.norm.pdf(y_vals, fair_mu, fair_sigma), y_vals, color='tab:blue', linestyle='--', linewidth=1.6, label='Normal ref' if label else None)
        ax.set_ylim(-y_lim, y_lim)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_xticks([])
        ax.grid(True, alpha=0.3)
        if label: ax.legend(loc='upper right', fontsize=7)

    # Row 0
    ax0 = plt.subplot(gs[0, 0])
    for i in range(display_paths): ax0.plot(paths_gauss[i], alpha=0.8, linewidth=1.4)
    ax0.set_title("BASELINE 1 — GAUSSIAN GBM (μ, σ fitted to empirical data)", fontweight='bold', fontsize=11)
    ax0.set_ylabel("Cum. Log-Return", fontsize=9); ax0.set_xlabel("Trading Days", fontsize=9); ax0.grid(True, alpha=0.35)
    add_density_panel(plt.subplot(gs[0, 1]), mc_gauss.flatten(), 'tab:blue')

    # Row 1
    ax1 = plt.subplot(gs[1, 0])
    for i in range(display_paths): ax1.plot(paths_t[i], alpha=0.8, linewidth=1.4)
    ax1.set_title(f"BASELINE 2 — STUDENT-t MC (df={DF}, honest fat-tail reference)", fontweight='bold', fontsize=11)
    ax1.set_ylabel("Cum. Log-Return", fontsize=9); ax1.set_xlabel("Trading Days", fontsize=9); ax1.grid(True, alpha=0.35)
    add_density_panel(plt.subplot(gs[1, 1]), mc_t.flatten(), 'tab:green')

    # Row 2
    ax2 = plt.subplot(gs[2, 0])
    for i in range(display_paths): ax2.plot(sde_paths[i], alpha=0.8, linewidth=1.4)
    ax2.set_title("METHOD — SCORE-BASED DIFFUSION MODEL", fontweight='bold', fontsize=11)
    ax2.set_ylabel("Cum. Log-Return", fontsize=9); ax2.set_xlabel("Trading Days", fontsize=9); ax2.grid(True, alpha=0.35)
    add_density_panel(plt.subplot(gs[2, 1]), sde_daily_flat, 'coral', label='SDE (learned)')

    fig.suptitle("SDE Diffusion Model vs. Fair Baselines — all methods calibrated to the same empirical dataset", fontsize=12, fontweight='bold', y=0.998)
    plt.tight_layout()
    plt.show()
    print("Done.")