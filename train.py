import torch
import torch.nn.functional as F 

from data import load_dataset_and_make_dataloaders
from UNetmodel import UNet 
from helpers import sample_sigma, c_in, c_out, c_skip, c_noise
import statistics
from pathlib import Path
from tqdm import tqdm
def compute_loss(model, y, sigma_data):
    '''one denoising loss for a batch of clean images y [B C H W]'''
    #draw one sigma per image
    B = y.shape[0]
    sigma = sample_sigma(B).to(y.device)  # sigma is made on CPU, move it next to y
    
    # reshape sigma to [B, 1, 1, 1] to use it with images
    s = sigma.view(-1, 1, 1, 1)

    # draw eps
    eps = torch.randn_like(y)
    x = y + s * eps

    #compute network input, target and the prediction
    # images use s, c_noise uses sigma
    prediction = model(c_in(s, sigma_data) * x, c_noise(sigma))
    target = (y - c_skip(s, sigma_data) * x) / c_out(s, sigma_data)
    
    #mse loss
    loss = F.mse_loss(prediction, target)
    return loss


def train_one_epoch(model, loader, optimizer, sigma_data, device):
    model.train()
    losses = []

    # one batch per step
    for y, _ in loader:
        y = y.to(device)  # move the batch to the device
        optimizer.zero_grad()
        loss = compute_loss(model, y, sigma_data)
        
        assert torch.isfinite(loss).item()
        
        loss.backward()
        #useful for the unet
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss.item())

    return statistics.mean(losses)
    

@torch.no_grad()
def evaluate(model, loader, sigma_data, device):
    model.eval()
    
    #mean loss over validation set
    losses = []

    for y, _ in loader:
        y = y.to(device)  # move the batch to the device
        loss = compute_loss(model, y, sigma_data)
        losses.append(loss.item())
        
    return statistics.mean(losses)


def main():
    BATCH_SIZE = 128
    LR = 1e-3
    NUM_EPOCH = 50
    NB_CHANNEL = 64
    NUM_BLOCKS = 2
    COND_CHANNEL = 128
    NUM_WORKERS = 2
    CHECKPOINT_PATH = Path('checkpoints/Unetmodel_cond_50.pt')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    # data
    dl, info = load_dataset_and_make_dataloaders(
        dataset_name='FashionMNIST', root_dir='data',
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=(device.type == 'cuda'),
    )
    sigma_data = info.sigma_data.item()  # tensor to float
    print('sigma_data:', sigma_data)

    # model and optimizer
    config = dict(
        image_channels=info.image_channels,
        nb_channels=NB_CHANNEL,
        num_blocks=NUM_BLOCKS,
        cond_channels=COND_CHANNEL,
    )
    model = UNet(**config).to(device)  # move to device before making the optimizer
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCH)

    
    print('Parameters:', sum(p.numel() for p in model.parameters()))

    # training
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float('inf')

    for epoch in tqdm(range(NUM_EPOCH)):
        train_loss = train_one_epoch(model, dl.train, optimizer, sigma_data, device)
        valid_loss = evaluate(model, dl.valid, sigma_data, device)
        print(f'Epoch {epoch + 1}/{NUM_EPOCH}: train loss = {train_loss:.4f}, valid loss = {valid_loss:.4f}')

        if valid_loss < best_loss:
            # save every epoch, with what sampling needs to rebuild the model
            torch.save({
                'model': model.state_dict(),
                'config': config,
                'sigma_data': sigma_data,
                'epoch': epoch + 1,
            }, CHECKPOINT_PATH)
            best_loss = valid_loss
        scheduler.step()


if __name__ == '__main__':
    main()
