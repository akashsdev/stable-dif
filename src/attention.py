import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SelfAttention(nn.Module):
    def __init__(self, n_heads: int, d_embed: int, in_proj_bias = True, out_proj_bias = True):
        super().__init__()
        
        self.in_proj = nn.Linear(d_embed, 3*d_embed, bias=in_proj_bias)
        self.out_proj = nn.Linear(d_embed, d_embed, bias=out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed / n_heads
        
    def forward(self, x: torch.Tensor, casual_mask = False):
        # x: B, Seq_len, Dim --- text embedding 
        
        input_shape = x.shape
        batch_size, seqence_length, d_embed = input_shape
        
        interim_shape = (batch_size, seqence_length, self.n_heads, self.d_head)
        
        #x: B, Seq_len, Dim -> B, Seq_len, 3*Dim note- linear trnaformation only applie ot he last layer   
        q, k, v = self.in_proj(x).chunk(3, dim=-1) # B, Seq_len, Dim
        
        # B, SQ, Dim -> # B, SQ, H, DIM/H  ----> # B, H, SQ, DIM/H
        q = q.view(interim_shape).transpose(1, 2)
        k = k.view(interim_shape).transpose(1, 2)
        v = v.view(interim_shape).transpose(1, 2)
        
        # q * K-transpose
        weight = q @ k.transpose(-1, -2)   #B, H, SQ, SQ
        
        if casual_mask:
            # mask where the upper triangle (above pricinpal diagonal) is made of 1
            """
            In causal (autoregressive) models (like GPT), 
            when predicting the next token at position i, 
            the model should not look ahead at future tokens (j > i).
            
            The causal mask enforces this restriction inside the attention mechanism.
            """
            
            mask = torch.ones_like(weight, dtype=torch.bool).triu(1) 
            weight.masked_fill_(mask, -torch.inf)
        
        weight /= math.sqrt(self.d_head) #B, H, SQ, SQ
        
        # Each row of the attention matrix corresponds to a single query token attending to all key tokens.
        # We want probabilities over keys.
        # So we normalize along the last dimension:
        
        weight = F.softmax(weight, dim=1) #B, H, SQ, SQ
        
        output = weight @ v  #B, H, SQ, DIM/H
        
        output = output.transpose(1,2) #B, SQ, H, DIM/H
        
        """ 
            PyTorch tensors are stored in row-major order (like NumPy).
            That means the last dimension is contiguous in memory.

            So in [B, Seq_len, H, d_head]:

            d_head varies fastest, then H, then Seq_len, then B.
            When you reshape to [B, Seq_len, d_embed], 
            PyTorch just fuses the last two contiguous axes [H, d_head] → [d_embed], 
            because they sit next to each other in memory.
        """
        output = output.reshape(input_shape) # B, Seq_len, Dim --- text embedding 
        
        #transformation 
        output =  self.out_proj(output)
        
        return output
    
    
class CrossAttention(nn.Module):
    
    def __init__(self, n_head : int, d_embd: int, d_cross: int, in_proj_bias = True, out_proj_bias = True):
        super().__init__()
        
        self.q_proj = nn.Linear(d_embd, d_embd, bias= in_proj_bias)
        self.k_proj = nn.Linear(d_embd, d_embd, bias= in_proj_bias)
        self.v_proj = nn.Linear(d_embd, d_embd, bias= in_proj_bias)
        
        self.out_proj = nn.Linear(d_embd, d_embd, bias=out_proj_bias)
        self.n_heads = n_head
        self.d_head = d_embd // n_head
    
    def forward(self, x, y):
        
        # x latent
        # y context
        
        input_shape = x.shape
        batch_size, seq_len, d_embd = input_shape
        
        interim_shape = (batch_size, -1, self.n_heads, self.d_head) 
        
        #image patches 
        q = self.q_proj(x)
        
        #text embedding
        k = self.k_proj(y)
        v = self.v_proj(y)
        
        # B, SQ, Dim -> # B, SQ, H, DIM/H  ----> # B, H, SQ, DIM/H
        q = q.view(interim_shape).transpose(1,2)
        k = k.view(interim_shape).transpose(1,2)
        v = v.view(interim_shape).transpose(1,2)
         
        weight = q @ k.transpose(-1, -2)
        weight /= math.sqrt(self.d_head)
        
        weight = F.softmax(weight, dim = -1)
        
        output = weight @ v
        
        # continious stores data in a continious block of memory
        output = output.transpose(1,2).continious() 
        
        output = output.view(input_shape)
        output = self.out_proj(output)
        
        return output