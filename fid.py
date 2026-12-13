import torch
from torchvision.datasets import CelebA, FashionMNIST
import torchvision.transforms as T
from torch.utils.data import Subset, DataLoader
from diffusion_model import Model as CondModel
from model import Model as BaselineModel
from UNetmodel import UNet
from sample import sample
from torchmetrics.image.fid import FrechetInceptionDistance


def load_model(path, device, model_class):
    checkpoints = torch.load(path, map_location=device, weights_only=True)
    #init an empty model with the same config
    model = model_class(**checkpoints['config'])
    
    #load the saved weuight from the previous training
    model.load_state_dict(checkpoints['model'])
    model.eval().to(device)
    
    #i need sigma data later
    return model, checkpoints['sigma_data']

def to_fid_input(x):
    '''function that map images between 0 and 1 and then repeat gs image three time to have 3 channels'''
    x = x.clamp(-1, 1).add(1).div(2)
    if x.shape[1] == 1:
        x = x.tile(1, 3, 1, 1)
    return x



def get_reference_set(dataset_name, root_dir, train=False):
    # default: held-out test split, never seen in training
    # train=True: training images, used for the real vs real floor
    # transforms must stay identical to the ones in data.py
    match dataset_name:

        case 'FashionMNIST':
            t = T.Compose([T.ToTensor(), T.Pad(2), T.Normalize(mean=(0.5,), std=(0.5,))])
            return FashionMNIST(root_dir, train=train, download=True, transform=t)

        case 'CelebA':
            t = T.Compose([T.ToTensor(), T.CenterCrop(178), T.Resize(64, antialias=True), T.Normalize(mean=(0.5,), std=(0.5,))])
            return CelebA(root_dir, split='train' if train else 'test', download=True, transform=t)

        case other:
            raise RuntimeError('Unknown dataset: ' + other)

def real_batches(dataset, n, batch_size):
    first_n = Subset(dataset, range(n))
    dl = DataLoader(first_n, batch_size=batch_size, shuffle=False)

    # each batch is (images, labels), keep only the images
    for image, label in dl:
        yield image


def fake_batches(model, sigma_data, n_images, steps, device, num_channels, shape, batch_size):
    # generate batch by batch so only batch_size images are on the GPU at once
    done = 0
    while done < n_images:
        # the last batch can be smaller
        b = min(batch_size, n_images - done)
        x = sample(model, sigma_data, b, steps, device, num_channels, shape)
        yield x
        done += b

def feed(fid, batches, real, device):
    for x in batches:
        x = x.to(device)
        fid.update(to_fid_input(x), real)




def main():
    '''compute fid between the generated image and the real images'''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N = 10000
    BATCH_SIZE = 64
    STEP = 50
    SEED = 47
    blmodel, blsigma_data = load_model(r"checkpoints/model.pt", device, BaselineModel)
    condmodel, condsigma_data = load_model(r"checkpoints/model_cond.pt", device, CondModel)
    condmodel_50, condsigma_data_50 = load_model(r"checkpoints/model_cond_50.pt",device, CondModel)
    unet_50, unetsigma_data_50 = load_model(r"checkpoints/Unetmodel_cond_50.pt", device, UNet)

    fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False).to(device)

    ds = get_reference_set("FashionMNIST", root_dir='data')

    C, H, W = ds[0][0].shape

    # reference: test images on the real side, fed once
    feed(fid, real_batches(ds, N, BATCH_SIZE), True, device)

    # check: the same test images as fake, should be ~0
    feed(fid, real_batches(ds, N, BATCH_SIZE), False, device)
    print(f"FID SCORE same test images (check, ~0): {fid.compute()}")
    fid.reset()

    # floor: other real images (train split), best score possible at this N
    train_ds = get_reference_set("FashionMNIST", root_dir='data', train=True)
    feed(fid, real_batches(train_ds, N, BATCH_SIZE), False, device)
    print(f"FID SCORE real vs real floor: {fid.compute()}")
    fid.reset()

    # same seed for both models so they start from the same noise
    torch.manual_seed(SEED)
    feed(fid, fake_batches(blmodel, blsigma_data, N, STEP, device, C, (H, W), BATCH_SIZE), False, device)
    print(f"FID SCORE baseline: {fid.compute()}")
    fid.reset()

    torch.manual_seed(SEED)
    feed(fid, fake_batches(condmodel, condsigma_data, N, STEP, device, C, (H, W), BATCH_SIZE), False, device)
    print(f"FID SCORE conditioned: {fid.compute()}")
    fid.reset()

    torch.manual_seed(SEED)
    feed(fid, fake_batches(condmodel_50, condsigma_data_50, N, STEP, device, C, (H, W), BATCH_SIZE), False, device)
    print(f"FID SCORE conditioned trained with 50 epochs: {fid.compute()}")
    fid.reset()

    torch.manual_seed(SEED)
    feed(fid, fake_batches(unet_50, unetsigma_data_50, N, STEP, device, C, (H, W), BATCH_SIZE), False, device)
    print(f"FID SCORE unetmodel trained with 50 epochs: {fid.compute()}")
    fid.reset()

def main_celeba():
    '''compute fid between the generated image and the real images'''
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N = 10000
    BATCH_SIZE = 64
    STEP = 50
    SEED = 47

    unet, unetsigma_data = load_model(r"checkpoints/Unetmodel_celeba.pt", device, UNet)

    fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False).to(device)

    ds = get_reference_set("CelebA", root_dir='data')

    C, H, W = ds[0][0].shape

    # reference: test images on the real side, fed once
    feed(fid, real_batches(ds, N, BATCH_SIZE), True, device)

    # check: the same test images as fake, should be ~0
    feed(fid, real_batches(ds, N, BATCH_SIZE), False, device)
    print(f"FID SCORE same test images (check, ~0): {fid.compute()}")
    fid.reset()

    # floor: other real images (train split), best score possible at this N
    train_ds = get_reference_set("CelebA", root_dir='data', train=True)
    feed(fid, real_batches(train_ds, N, BATCH_SIZE), False, device)
    print(f"FID SCORE real vs real floor: {fid.compute()}")
    fid.reset()

    # same seed for both models so they start from the same noise
    torch.manual_seed(SEED)
    feed(fid, fake_batches(unet, unetsigma_data, N, STEP, device, C, (H, W), BATCH_SIZE), False, device)
    print(f"FID SCORE UNet: {fid.compute()}")
    fid.reset()


if __name__ == '__main__':
    main_celeba()
