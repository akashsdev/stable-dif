import torch
import torch.nn as nn
import torch.nn.functional as F 

from attention import SelfAttention, CrossAttention


class TimeEmbedding(nn.Module):
    def __init__(self, t_embd : int):
        super().__init__()
        self.linear_1 = nn.Linear(t_embd, 4*t_embd)
        self.linear_2 = nn.Linear(4*t_embd, 4*t_embd)
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        
        # t (1, 320) -> t (1, 1280)
        t = self.linear_1(t)
        
        t = nn.SiLU()
        
        t = self.linear_2(t) # (1, 1280)
        
        return t
        
        

class SwitchSequential(nn.Sequential):
    def __init__(self, x: torch.Tensor, context: torch.tensor, time: torch.Tensor) -> torch.Tensor:
        for layer in self:
            if isinstance(layer, UNET_AttentionBlock):
                x = layer(x, context)
            elif isinstance(layer, UNET_ResidualBlock)
                x = layer(x, time)
            else:
                x = layer(x)
        return x

class UNET(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.enoders = nn.ModuleList([
            # B, 4, H/8, W/8 -> B, 320, H/8, W/8
            SwitchSequential(nn.Conv2d(4, 320, kernel_size=3, padding=1)),
            SwitchSequential(UNET_ResidualBlock(320, 320), UNET_AttentionBlock(8, 40)),
            SwitchSequential(UNET_ResidualBlock(320, 320), UNET_AttentionBlock(8, 40)),
            
            # B, 320, H/8, W/8 -> B, 320, H/16, W/16
            SwitchSequential(nn.Conv2d(320, 320, kernel_size=3, stride=2, padding=1)),
            SwitchSequential(UNET_ResidualBlock(320, 640), UNET_AttentionBlock(8, 80)),
            SwitchSequential(UNET_ResidualBlock(320, 640), UNET_AttentionBlock(8, 80)),
            
            # B, 640, H/16, W/16 -> B, 640, H/32, W/32
            SwitchSequential(nn.Conv2d(640, 640, kernel_size=3, stride=2, padding=1)),
            SwitchSequential(UNET_ResidualBlock(640, 1280), UNET_AttentionBlock(8, 160)),
            SwitchSequential(UNET_ResidualBlock(640, 1280), UNET_AttentionBlock(8, 160)),
            
            # B, 640, H/32, W/32 -> B, 1280, H/64, W/64
            SwitchSequential(nn.Conv2d(1280, 1280, kernel_size=3, stride=2, padding=1)),
            SwitchSequential(UNET_ResidualBlock(1280, 1280)),
            SwitchSequential(UNET_ResidualBlock(1280, 1280)), #B, 1280, H/64, W/64
        ])
        
        self.bottleneck = SwitchSequential(
            UNET_ResidualBlock(1280, 1280), 
            UNET_AttentionBlock(8, 160),
            UNET_ResidualBlock(1280, 1280), # B, 1280, H/64, W/64
        )
        
        self.decoders = nn.ModuleList([
            # B, 2560, H/64, W/64 -> # B, 1280, H/64, W/64
            # 2560 because of skip connection from encoder :
            # B, 1280, H/64, W/64 + (skip connection) B, 1280, H/64, W/64 adds channels
            SwitchSequential(UNET_ResidualBlock(2560, 1280)),
            SwitchSequential(UNET_ResidualBlock(2560, 1280)),
            SwitchSequential(UNET_ResidualBlock(2560, 1280), UpSample(1280)),
        ])

class Diffusion(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.time_embd = TimeEmbedding(320)
        
        self.unet = UNET()
        
        self.final = UNET_OutputLayer(320, 4)
        
    def forward(self, latent: torch.Tensor, context: torch.tensor, time: torch.Tensor):
        # latent input -> B, 4, H/8, W/8
        # context -> B, Seq_len, d_embd
        # time -> (1, 320)
        """ 
            Here Time I have taken 320
            But actually encoded in 1280 as features will increase 1,2,4,4
            so to address them it will be transformed
        """
        #(1, 320) -> (1, 1280)
        time = self.time_embd(time)
        
        # B, 4, H/8/ w/8 -> B, 320, H/8, W/8 
        output = self.unet(latent, context, time)
        
        output = self.final(output)
        
        return output