import torch
import torch.nn as nn
import torch.nn.functional as F 
from attention import SelfAttention

class CLIPEmbedded(nn.Module):
    def __init__(self, n_vocab: int, n_embd: int, n_tokens : int):
        super().__init__()
        
        self.token_embedding = nn.Embedding(n_vocab, n_embd)
        self.positional_embedding = nn.parameter(torch.zeros(n_tokens, n_embd))
        
    def forward(self, x):
        
        # A sentence is converted with a tokenizer to token ex-[23, 46, 58]
        # token values has to be less than n_vocab
        # nn.embdedding a learnable look up table where 
        # parameters and corelations are updted
        # Tokenizer = fixed dictionary: text → integer ID
        # Embedding = learnable table: integer ID → dense vector
        
        # x -> B, seq_len
                
        x = self.token_embedding(x)  # B, seq_len, n_embd
        
        # It’s a learnable lookup table: 
        # one vector per position (0,1,2,..., n_tokens-1).
        # So each token embedding gets its 
        # corresponding positional vector added:
        """
        x[b, 0] = token_embedding(word0) + pos_embedding(0)
        x[b, 1] = token_embedding(word1) + pos_embedding(1)
        ...
        x[b, seq_len-1] = token_embedding(wordN) + pos_embedding(N)
        """
        pos =  self.positional_embedding[ : x.size(1)] # seq_len, n_embd
        pos = pos.unsqeeze(0) # 1, seq_len, n_embd
        
        x = x + pos # B, seq_len, n_embd
        
        # x += self.positional_embedding()
        
        return x 


class CLIPLayer(nn.Module):
    def __init__(self, n_head: int, n_embd: int):
        super().__init__()
         
        self.layernorm_1 = nn.LayerNorm(n_embd)
        self.attention = SelfAttention(n_head, n_embd) # Attention Class 
        self.layernorm_2 = nn.LayerNorm(n_embd)
        self.linear_1 = nn.Linear(n_embd, 4*n_embd)
        self.linear_2 = nn.Linear(4*n_embd, n_embd)
        
    def forward(self, x) -> torch.Tensor:
        # B, Seq_len, n_embd
        
        # transformer architecture
        residue = x
        
        # multihead self attention
        x= self.layernorm_1(x) 
        x= self.attention(x, casual_mask =True) # forward Attention class
        x += residue
        
        # feed forward
        residue = x
        x = self.layernorm_2(x)
        x = self.linear_1(x)
        #Swish(x)=x⋅σ(βx)   for β = 1.702 --> GeLU
        x = x * torch.sigmoid(1.702*x) # quick GelU
        x = self.linear_2(x)
        x += residue
        
        return x
        
                
         
    


class CLIP(nn.Module):
    def __init__(self):
        
        self.embedding = CLIPEmbedded(49408, 768, 77)
        
        # 12 transforme layers where each layer takes a vector 
        # with size(-1) as 768 
        # and return the tensor with same size(-1) as 768 
        # for attention + feedforward
        self.layers = nn.ModuleList([
            CLIPLayer(12, 768) for i in range(12)
        ])
        
        self.layernorm = nn.LayerNorm(768)
        
    def forward(self, tokens: torch.LongTensor) -> torch.FloatTensor:
        tokens = tokens.type(torch.long)
        
        state = self.embedding(tokens) # B, Seq_len, n_embd
        
        for layer in self.layers:
            state = layer(state) # B, Seq_len, n_embd  for 12 layers
        
        output = self.layernorm(state) # B, Seq_len, n_embd
        
        return output