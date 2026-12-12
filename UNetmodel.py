import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusion_model import NoiseEmbedding, ResidualBlock

class UNet(nn.Module):
    def __init__(
        self,
        image_channels: int,    # rgb image or grayscale image
        nb_channels: int,       # internal featire map
        num_blocks: int,        # residual blocks
        cond_channels: int,     # size of the noise embedding
    ) -> None:
        
        super().__init__()

        C = nb_channels
        
        self.noise_emb = NoiseEmbedding(cond_channels)
        
        self.conv_in = nn.Conv2d(image_channels, C, kernel_size=3, padding=1)
        self.enc_in = nn.ModuleList([ResidualBlock(C, cond_channels) for _ in range(num_blocks)])

        self.down1 = nn.Conv2d(C, 2 * C, kernel_size=3, stride=2, padding=1)
        self.enc1 = nn.ModuleList([ResidualBlock(2 * C, cond_channels) for _ in range(num_blocks)])

        self.down2 = nn.Conv2d(2 * C, 4 * C, kernel_size=3, stride=2, padding=1)
        self.center = nn.ModuleList([ResidualBlock(4 * C, cond_channels) for _ in range(num_blocks)])

        self.up2 = nn.Conv2d(4 * C, 2 * C, kernel_size=3, padding=1)
        self.dec2 = nn.ModuleList([ResidualBlock(2 * C, cond_channels) for _ in range(num_blocks)])

        self.up1 = nn.Conv2d(2 * C, C, kernel_size=3,padding=1)
        self.dec1 = nn.ModuleList([ResidualBlock(C, cond_channels) for _ in range(num_blocks)])

        self.merge2 = nn.Conv2d(4 * C, 2 * C, 1)
        self.merge1 = nn.Conv2d(2*C, C, 1)

        self.conv_out = nn.Conv2d(C, image_channels, kernel_size=3, padding=1)
        
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    
    def forward(self, noisy_input: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        cond = self.noise_emb(c_noise) 
        x = self.conv_in(noisy_input)
        for block in self.enc_in:
            x = block(x, cond)

        #save for the latest merge
        skip1 = x

        #downscale starts here 
        #channel double and h, w decrease by factor 2
        x = self.down1(x)                   
        for block in self.enc1:
            x = block(x, cond)

        #save for the inner merge later
        skip2 = x 

        x = self.down2(x)
        for block in self.center:
            x = block(x, cond)


        # upscale starts here
        # channel reduce and size increase by interpolation
        # we need to upsacle before up 
        x = F.interpolate(x, scale_factor=2, mode='nearest') 
        x = self.up2(x)
        x = torch.cat((x, skip2), dim=1)
        x = self.merge2(x)
        for block in self.dec2:
            x = block(x, cond)

        x = F.interpolate(x, scale_factor=2, mode='nearest') 
        x = self.up1(x)
        x = torch.cat((x, skip1), dim=1)
        x = self.merge1(x)
        for block in self.dec1:
            x = block(x, cond)

        return self.conv_out(x)


    
    
    
    
