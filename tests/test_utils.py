import math

import numpy as np
import torch

from models.utils import DDPM_Scheduler, set_seed


def test_scheduler_buffer_shapes():
    n = 1000
    scheduler = DDPM_Scheduler(num_time_steps=n)
    assert scheduler.beta.shape == (n,)
    assert scheduler.alpha.shape == (n,)


def test_scheduler_beta_endpoints_and_monotonicity():
    scheduler = DDPM_Scheduler(num_time_steps=1000)
    assert math.isclose(scheduler.beta[0].item(), 1e-4, rel_tol=1e-6)
    assert math.isclose(scheduler.beta[-1].item(), 0.02, rel_tol=1e-6)
    # linspace is strictly increasing
    assert torch.all(scheduler.beta[1:] > scheduler.beta[:-1])


def test_scheduler_alpha_is_cumprod_of_one_minus_beta():
    scheduler = DDPM_Scheduler(num_time_steps=50)
    expected = torch.cumprod(1 - scheduler.beta, dim=0)
    assert torch.allclose(scheduler.alpha, expected)
    # alpha_bar is non-increasing and bounded in (0, 1]
    assert torch.all(scheduler.alpha[1:] <= scheduler.alpha[:-1])
    assert torch.all(scheduler.alpha > 0) and torch.all(scheduler.alpha <= 1)


def test_scheduler_no_grad():
    scheduler = DDPM_Scheduler(num_time_steps=10)
    assert scheduler.beta.requires_grad is False
    assert scheduler.alpha.requires_grad is False


def test_scheduler_forward_returns_indexed_values():
    scheduler = DDPM_Scheduler(num_time_steps=1000)
    beta, alpha = scheduler(999)
    assert torch.equal(beta, scheduler.beta[999])
    assert torch.equal(alpha, scheduler.alpha[999])


def test_scheduler_forward_tensor_index():
    scheduler = DDPM_Scheduler(num_time_steps=100)
    t = torch.tensor([0, 10, 99])
    beta, alpha = scheduler(t)
    assert beta.shape == (3,)
    assert alpha.shape == (3,)
    assert torch.equal(beta, scheduler.beta[t])


def test_set_seed_makes_torch_reproducible():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    b = torch.randn(5)
    assert torch.equal(a, b)


def test_set_seed_seeds_numpy_and_random():
    import random

    set_seed(7)
    n1, r1 = np.random.rand(3), [random.random() for _ in range(3)]
    set_seed(7)
    n2, r2 = np.random.rand(3), [random.random() for _ in range(3)]
    assert np.array_equal(n1, n2)
    assert r1 == r2


def test_set_seed_sets_cudnn_flags():
    set_seed(1)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_different_seeds_differ():
    set_seed(1)
    a = torch.randn(10)
    set_seed(2)
    b = torch.randn(10)
    assert not torch.equal(a, b)
