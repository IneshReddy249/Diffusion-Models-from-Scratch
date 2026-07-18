import math

import matplotlib
import torch

matplotlib.use("Agg")

from models.ddpm_basic import ddpm_simple, sinusoidalEmbeddings


def test_sinusoidal_embeddings_shape():
    emb = sinusoidalEmbeddings(time_steps=20, embed_dim=16)
    assert emb.shape == (20, 16)


def test_sinusoidal_embeddings_even_odd_channels():
    time_steps, embed_dim = 10, 8
    emb = sinusoidalEmbeddings(time_steps, embed_dim)
    position = torch.arange(time_steps).unsqueeze(1).float()
    div = torch.exp(
        torch.arange(0, embed_dim, 2).float() * -(math.log(10000.0) / embed_dim)
    )
    assert torch.allclose(emb[:, 0::2], torch.sin(position * div))
    assert torch.allclose(emb[:, 1::2], torch.cos(position * div))


def test_sinusoidal_embeddings_first_position_is_zero_sin_one_cos():
    emb = sinusoidalEmbeddings(time_steps=5, embed_dim=6)
    # position 0 -> sin(0)=0 on even indices, cos(0)=1 on odd indices
    assert torch.allclose(emb[0, 0::2], torch.zeros_like(emb[0, 0::2]))
    assert torch.allclose(emb[0, 1::2], torch.ones_like(emb[0, 1::2]))


def test_sinusoidal_embeddings_bounded():
    emb = sinusoidalEmbeddings(time_steps=50, embed_dim=32)
    assert torch.all(emb <= 1.0 + 1e-6)
    assert torch.all(emb >= -1.0 - 1e-6)


def test_ddpm_simple_forward_shape():
    model = ddpm_simple(time_steps=1000, embed_dim=784)
    x = torch.randn(4, 1, 28, 28)
    t = torch.arange(4)
    out = model(x, t)
    assert out.shape == (4, 1, 28, 28)


def test_ddpm_simple_embeddings_frozen():
    model = ddpm_simple(time_steps=100, embed_dim=784)
    assert model.embeddings.requires_grad is False


def test_ddpm_simple_backward_updates_layers():
    model = ddpm_simple(time_steps=100, embed_dim=784)
    x = torch.randn(2, 1, 28, 28)
    t = torch.tensor([0, 1])
    out = model(x, t)
    out.sum().backward()
    assert model.l1.weight.grad is not None
    assert model.l5.weight.grad is not None


def test_ddpm_simple_is_time_conditioned():
    torch.manual_seed(0)
    model = ddpm_simple(time_steps=100, embed_dim=784)
    x = torch.randn(1, 1, 28, 28)
    out_a = model(x, torch.tensor([0]))
    out_b = model(x, torch.tensor([50]))
    # different timesteps add different embeddings -> different outputs
    assert not torch.allclose(out_a, out_b)
