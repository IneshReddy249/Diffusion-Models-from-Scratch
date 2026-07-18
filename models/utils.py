import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import List
import random
import math
import pdb
import numpy as np

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

def sinusoidal_embeddings(time_steps: int, embed_dim: int):
    position = torch.arange(time_steps).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, embed_dim, 2).float() * -(math.log(10000.0) / embed_dim))
    embeddings = torch.zeros(time_steps, embed_dim, requires_grad=False)
    embeddings[:, 0::2] = torch.sin(position * div)
    embeddings[:, 1::2] = torch.cos(position * div)
    return embeddings

def denoise_step(model, scheduler, z, t):
    temp = scheduler.beta[t] / (torch.sqrt(1 - scheduler.alpha[t]) * torch.sqrt(1 - scheduler.beta[t]))
    return (1 / torch.sqrt(1 - scheduler.beta[t])) * z - (temp * model(z.cuda(), t).cpu())

def tensor_to_image(x):
    x = rearrange(x.squeeze(0), 'c h w -> h w c').detach()
    return x.numpy()

class DDPM_Scheduler(nn.Module):
    def __init__(self, num_time_steps: int=1000):
        super().__init__()
        self.beta = torch.linspace(1e-4, 0.02, num_time_steps, requires_grad=False)
        alpha = 1 - self.beta
        self.alpha = torch.cumprod(alpha, dim=0).requires_grad_(False)

    def forward(self, t):
        return self.beta[t], self.alpha[t]

def main():
    scheduler = DDPM_Scheduler(num_time_steps=1000)
    print(scheduler(999))

if __name__ == '__main__':
    main()