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
    """D(x, sigma) = c_skip·x + c_out·F(c_in·x, c_noise)
    sigma must already be of shape [B, 1, 1, 1]"""
    with torch.no_grad():
        #first let's check the coefficient shape
        cin = c_in(sigma, sigma_data)
        cout = c_out(sigma, sigma_data)
        cskip = c_skip(sigma, sigma_data)
        
        cnoise = c_noise(sigma)
        
        #c_in c_out c_skip should be of shape [B 1 1 1]
        if len(cin.shape) != 4: raise ValueError(f"cin shape {cin.shape} is not [B, 1, 1, 1]")
        assert cin.shape == cout.shape == cskip.shape
        # the model wants c_noise as [B]
        # reshape(-1) always gives 1-D, squeeze() gives 0-D when B = 1
        cnoise = cnoise.reshape(-1)
        
        prediction = model(cin * x, cnoise)
        denoised = cskip * x + cout * prediction
        return denoised