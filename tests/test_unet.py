import math

import torch

from models.unet import (
    UNET,
    Attention,
    ResBlock,
    SinusoidalEmbeddings,
    UnetLayer,
)


def test_sinusoidal_embeddings_forward_shape():
    emb = SinusoidalEmbeddings(time_steps=100, embed_dim=64, device="cpu")
    t = torch.tensor([0, 5, 42])
    out = emb(t)
    # returns [batch, embed_dim, 1, 1] for broadcasting over feature maps
    assert out.shape == (3, 64, 1, 1)


def test_sinusoidal_embeddings_values():
    time_steps, embed_dim = 20, 8
    emb = SinusoidalEmbeddings(time_steps, embed_dim, device="cpu")
    position = torch.arange(time_steps).unsqueeze(1).float()
    div = torch.exp(
        torch.arange(0, embed_dim, 2).float() * -(math.log(10000.0) / embed_dim)
    )
    expected = torch.zeros(time_steps, embed_dim)
    expected[:, 0::2] = torch.sin(position * div)
    expected[:, 1::2] = torch.cos(position * div)
    t = torch.tensor([0, 3, 19])
    assert torch.allclose(emb(t).squeeze(-1).squeeze(-1), expected[t])


def test_resblock_preserves_shape_and_residual():
    C, num_groups = 32, 8
    block = ResBlock(C=C, num_groups=num_groups, dropout_prob=0.0)
    block.eval()
    x = torch.randn(2, C, 16, 16)
    embeddings = torch.zeros(2, C, 1, 1)
    out = block(x, embeddings)
    assert out.shape == x.shape


def test_resblock_uses_embeddings_channel_slice():
    C, num_groups = 16, 4
    block = ResBlock(C=C, num_groups=num_groups, dropout_prob=0.0)
    block.eval()
    x = torch.randn(1, C, 8, 8)
    # embeddings has more channels than x; only first C are used
    embeddings = torch.randn(1, 64, 1, 1)
    out = block(x, embeddings)
    assert out.shape == x.shape


def test_attention_preserves_shape():
    C = 32
    attn = Attention(C=C, num_heads=4, dropout_prob=0.0)
    attn.eval()
    x = torch.randn(2, C, 8, 8)
    out = attn(x)
    assert out.shape == x.shape


def test_unet_layer_downscale_shapes():
    C, num_groups = 64, 32
    layer = UnetLayer(
        upscale=False,
        attention=True,
        num_groups=num_groups,
        dropout_prob=0.0,
        num_heads=8,
        C=C,
    )
    layer.eval()
    x = torch.randn(2, C, 16, 16)
    embeddings = torch.zeros(2, C, 1, 1)
    out, residual = layer(x, embeddings)
    # downscale conv: channels double, spatial halved
    assert out.shape == (2, C * 2, 8, 8)
    assert residual.shape == (2, C, 16, 16)


def test_unet_layer_upscale_shapes():
    C, num_groups = 128, 32
    layer = UnetLayer(
        upscale=True,
        attention=False,
        num_groups=num_groups,
        dropout_prob=0.0,
        num_heads=8,
        C=C,
    )
    layer.eval()
    x = torch.randn(1, C, 8, 8)
    embeddings = torch.zeros(1, C, 1, 1)
    out, residual = layer(x, embeddings)
    # upscale conv: channels halved, spatial doubled
    assert out.shape == (1, C // 2, 16, 16)
    assert residual.shape == (1, C, 8, 8)


def test_unet_layer_without_attention_has_no_attention_layer():
    layer = UnetLayer(
        upscale=False,
        attention=False,
        num_groups=32,
        dropout_prob=0.0,
        num_heads=8,
        C=64,
    )
    assert not hasattr(layer, "attention_layer")


def test_unet_forward_shape_cpu():
    model = UNET(device="cpu", time_steps=1000)
    model.eval()
    x = torch.randn(2, 1, 32, 32)
    t = torch.tensor([0, 500])
    out = model(x, t)
    assert out.shape == (2, 1, 32, 32)


def test_unet_layer_count():
    model = UNET(device="cpu")
    assert model.num_layers == 6
    for i in range(1, 7):
        assert hasattr(model, f"Layer{i}")


def test_unet_backward_produces_gradients():
    model = UNET(device="cpu", time_steps=1000)
    x = torch.randn(1, 1, 32, 32)
    t = torch.tensor([10])
    out = model(x, t)
    out.sum().backward()
    assert model.shallow_conv.weight.grad is not None
    assert model.output_conv.weight.grad is not None
