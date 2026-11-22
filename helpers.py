import torch

def sample_sigma(n, loc=-1.2, scale=1.2, sigma_min=2e-3, sigma_max=80):
    # Copied from the instructions: log-normal p_noise
    return (torch.randn(n) * scale + loc).exp().clip(sigma_min, sigma_max)


def c_in(sigma, sigma_data):
    denominator = (sigma.square() + sigma_data**2).sqrt()
    return 1 / denominator
    
    
    
    
def c_out(sigma, sigma_data):
    denominator = (sigma.square() + sigma_data**2).sqrt()
    return sigma * sigma_data / denominator

def c_skip(sigma, sigma_data):
    denominator = (sigma.square() + sigma_data**2).sqrt()
    return sigma_data**2 / denominator.square()

def c_noise(sigma):
    return sigma.log() / 4


def denoise(model, x, sigma, sigma_data):
    """D(x, sigma) = c_skip·x + c_out·F(c_in·x, c_noise)"""
    with torch.no_grad():
        # TODO (step 2): handle sigma's shape here. c_in/c_out/c_skip need [B,1,1,1],
        # c_noise needs [B], and the Euler loop gives you a 0-D scalar.
        prediction = model(c_in(sigma, sigma_data) * x, c_noise(sigma))
        denoised = c_skip(sigma, sigma_data) * x + c_out(sigma, sigma_data) * prediction
        return denoised