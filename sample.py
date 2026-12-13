import torch
from PIL import Image
from torchvision.utils import make_grid

from diffusion_model import Model
from model import Model as BaselineModel
from UNetmodel import UNet
from helpers import denoise
import matplotlib.pyplot as plt
from pathlib import Path


def build_sigma_schedule(steps, rho=7, sigma_min=2e-3, sigma_max=80, show=False):
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = (max_inv_rho + torch.linspace(0, 1, steps) * (min_inv_rho - max_inv_rho)) ** rho
    if show:
        plt.figure(figsize=(11, 9))
        plt.plot(range(len(sigmas)), sigmas)
        plt.yscale('log')
        plt.grid(True)
        plt.show()
    
    return sigmas

def load_model(path, device, model_class=Model):
    checkpoints = torch.load(path, map_location=device, weights_only=True)
    #init an empty model with the same config
    model = model_class(**checkpoints['config'])
    
    #load the saved weuight from the previous training
    model.load_state_dict(checkpoints['model'])
    model.eval().to(device)
    
    #i need sigma data later
    return model, checkpoints['sigma_data']
    
@torch.no_grad()
def sample(model, sigma_data, n_images, steps, device, num_channels=1, shape=(32, 32)):
    # schedule on the same device as the images
    sigmas = build_sigma_schedule(steps).to(device)

    # start from pure noise, created once before the loop
    x = torch.randn(n_images, num_channels, shape[0], shape[1], device=device) * sigmas[0]

    for i in range(len(sigmas)):
        # denoise wants sigma as [B, 1, 1, 1]
        sigma = sigmas[i].expand(n_images, 1, 1, 1)
        # next noise level, 0 at the last step
        sigma_next = sigmas[i + 1] if i < len(sigmas) - 1 else 0

        D = denoise(model, x, sigma, sigma_data)
        d = (x - D) / sigma

        # Euler step: x keeps its value from one loop to the next
        x = x + d * (sigma_next - sigma)

    return x


@torch.no_grad()
def sample_with_history(model, sigma_data, n_images, steps, device, keep, num_channels=1, shape=(32, 32)):
        # schedule on the same device as the images
    sigmas = build_sigma_schedule(steps).to(device)

    # start from pure noise, created once before the loop
    x = torch.randn(n_images, num_channels, shape[0], shape[1], device=device) * sigmas[0]

    history = []

    for i in range(len(sigmas)):
        # denoise wants sigma as [B, 1, 1, 1]
        sigma = sigmas[i].expand(n_images, 1, 1, 1)
        # next noise level, 0 at the last step
        sigma_next = sigmas[i + 1] if i < len(sigmas) - 1 else 0

        D = denoise(model, x, sigma, sigma_data)

        if i in keep:
            history.append((sigmas[i], x, D))

        d = (x - D) / sigma

        # Euler step: x keeps its value from one loop to the next
        x = x + d * (sigma_next - sigma)

    return x, history

def save_grid(x, path, nrow=8):
    # [-1, 1] -> [0, 1] -> [0, 255], clamp only here for display
    x = x.clamp(-1, 1).add(1).div(2).mul(255).byte()

    # tile the batch into one image [C, H, W] (gray is copied to 3 channels)
    grid = make_grid(x, nrow=nrow)

    # PIL wants [H, W, C] as a numpy array on the CPU
    image = Image.fromarray(grid.permute(1, 2, 0).cpu().numpy())
    image.save(path)


def save_comparison(images, titles, path, nrow=8):
    # one panel per model, side by side, each sample drawn big (about 180 px instead of 32 px)
    fig, axes = plt.subplots(1, len(images), figsize=(10 * len(images), 10.6))

    for ax, x, title in zip(axes, images, titles):
        x = x.clamp(-1, 1).add(1).div(2)
        # white padding so the samples are clearly separated
        grid = make_grid(x, nrow=nrow, padding=2, pad_value=1)
        # nearest keeps the pixels sharp when the 32x32 images are scaled up
        ax.imshow(grid.permute(1, 2, 0).cpu().numpy(), interpolation='nearest')
        ax.set_title(title, fontsize=28)
        ax.axis('off')

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    SEED = 47
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = [
        ("Baseline (no noise conditioning)", r"checkpoints/model.pt", BaselineModel),
        ("Conditioned (conditional batch norm)", r"checkpoints/model_cond.pt", Model),
        ('Conditioned with 50 epochs', r"checkpoints/model_cond_50.pt", Model),
        ('UNet with 50 epochs', r"checkpoints/Unetmodel_cond_50.pt", UNet)
    ]

    images, titles = [], []
    for title, path, model_class in models:
        #load the model with the associated sigma_data
        model, sigma_data = load_model(path, device, model_class)

        # same seed for both models so they start from the same noise
        torch.manual_seed(SEED)
        images.append(sample(model, sigma_data, n_images=64, steps=50, device=device))
        titles.append(title)

    #let's create the folder for the grid, visualization
    save_path = 'samples'

    Path(save_path).mkdir(parents=True, exist_ok=True)

    save_filenamepath = Path(save_path) / "comparison.png"
    save_comparison(images, titles, save_filenamepath)

    print(f"File succesfully saved at {save_filenamepath}.")

def main_celeba():
    SEED = 47
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, sigma_data = load_model(r"checkpoints/Unetmodel_celeba.pt", device, UNet)

    torch.manual_seed(SEED)
    x = sample(model, sigma_data, n_images=64, steps=50, device=device, num_channels=3, shape=(64, 64))

    #let's create the folder for the grid, visualization
    save_path = 'samples_celeba'

    Path(save_path).mkdir(parents=True, exist_ok=True)

    save_filenamepath = Path(save_path) / "sample_unet_celeba.png"
    save_grid(x, save_filenamepath)

    print(f"File succesfully saved at {save_filenamepath}.")
    
    
    
    
if __name__ == '__main__':
    main_celeba()
    #build_sigma_schedule(50, show=True)
