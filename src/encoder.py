import torch
import torch.nn as nn
import torch.nn.functional as F 

from decoder import VAE_AttentionBlock, VAE_ResidualBlock

class VAE_encoder(nn.Sequential):
    
    def __init__(self):
        super().__init__(
            
            # B, channels, height, width -> B, 128, height, width
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            
            # B, 128, height, width -> B, 128, height, width
            VAE_ResidualBlock(128, 128),
            
            # B, 128, height, width -> B, 128, height, width
            VAE_ResidualBlock(128, 128),
            
            # B, 128, height, width -> B, 128, height/2, width/2
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
            
            # B, 128, height/2, width/2 -> B, 256, height/2, width/2
            VAE_ResidualBlock(128, 256),
            
            # B, 256, height/2, width/2 -> B, 256, height/2, width/2
            VAE_ResidualBlock(128, 128),
            
            # B, 128, height, width ->B, 128, height/2, width/2
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
            
            # B, 128, height/2, width/2 -> B, 256, height/2, width/2
            VAE_ResidualBlock(128, 256),
            
            # B, 256, height/2, width/2 -> B, 256, height/2, width/2
            VAE_ResidualBlock(256, 256),
            
            # B, 256, height/2, width/2 -> B, 128, height/4, width/4
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=0),
            
            # B, 256, height/4, width/4 -> B, 512, height/4, width/4
            VAE_ResidualBlock(256, 512),
            
            # B, 512, height/4, width/4 -> B, 512, height/4, width/4
            VAE_ResidualBlock(512, 512),
            
            # B, 512, height/4, width/4 -> B, 512, height/8, width/8
            nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1),
            
             # B, 512, height/8, width/8 -> B, 512, height/8, width/8
            VAE_ResidualBlock(512, 512),
            
            VAE_ResidualBlock(512, 512),
            
            VAE_ResidualBlock(512, 512),
            
            # B, 512, height/8, width/8 -> B, 512, height/8, width/8
            VAE_AttentionBlock(512, 512),
            
            VAE_ResidualBlock(512, 512),
            
            nn.GroupNorm(num_groups=32, num_channels=512),
            
            nn.SiLU(),
            
            # B, 512, height/8, width/8 -> B, 8, height/8, width/8
            nn.Conv2d(512, 8, kernel_size=3, padding=1),
            
            # B, B, height/8, width/8 -> B, 8, height/8, width/8
            nn.Conv2d(8, 8, kernel_size=1)   
        )
    
    def forward(self, x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor :
        
        # x : B, channel, height, width
        # Noise: B, 8, height/8, width/8
        
        for module in self:
            if getattr(module, 'stride', None) == 2:
                x = F.pad(x, (0, 1, 0, 1))
            x = module(x)
        
        # B, 8, height/8, width/8 ----> B, 4, height/8, width/8  x2 (one for mean and one for variance)
        mean, log_variance = torch.chunk(x, 2, dim=1) #chunks along channels
        
        #B, 4, height/8, width/8 
        log_variance = torch.clamp(log_variance, -30, 20)
        
        #B, 4, height/8, width/8 
        # we use variance as it is positive
        # log sigma^2 ---> e ^ log sigma^2 gives sigma^2 which is variance
        # log sigma^2 = 2 log sigma --->  e ^ 0.5 * 2 log sigma = sigma
        variance = log_variance.exp()
        std_dev = variance.sqrt() 
        
        #sampling
        # Z = N(0,1)  ideal
        # sample a point in ideal distribution z and predict std dev and mean from encoder
        # x = mean + stddev*z
        # Start with 𝜖 ∼ 𝑁(0,1)
        # Multiply by 𝜎 : 𝜎.𝜖 ∼ σ⋅ϵ∼N(0,σ2)
        # scales the spread of the bell curve
        # Add 𝜇 : μ+(σ⋅ϵ)∼N(μ,σ2)
        
        x = mean + std_dev*noise
        
        #scaling factor to adjust for std deviation in data which is ually around 5.5
        #even though it is supposed to be 1
        x*= 0.18215
        
        return x
        
        
        
        