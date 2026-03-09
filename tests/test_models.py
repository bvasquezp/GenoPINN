"""
Unit tests for GenoPINN neural network models.
"""

import pytest
import torch
import numpy as np

from genopinn.config import D_CHEMICAL, D_GENOMIC
from genopinn.models.d_eff_network import DEffNetwork
from genopinn.models.genopinn import GenoPINNTrainer
from genopinn.physics.fick import ConcentrationNetwork


@pytest.fixture
def batch_size():
    return 16


@pytest.fixture
def sample_inputs(batch_size):
    m = torch.randn(batch_size, D_CHEMICAL)
    phi = torch.randn(batch_size, D_GENOMIC)
    d_pampa = torch.rand(batch_size, 1) + 0.1  # Random positive values
    return m, phi, d_pampa


def test_deff_network_forward(sample_inputs, batch_size):
    """Test standard forward pass of DEffNetwork with D_PAMPA."""
    m, phi, d_pampa = sample_inputs
    net = DEffNetwork()
    
    # Forward pass
    d_eff = net(m, phi, d_pampa)
    
    # Check output shape
    assert d_eff.shape == (batch_size, 1)
    
    # Check physical constraint (D_eff must be positive due to softplus and D_PAMPA > 0)
    assert torch.all(d_eff > 0)


def test_deff_network_modulation_factor(sample_inputs, batch_size):
    """Test computation of just the modulation factor."""
    m, phi, _ = sample_inputs
    net = DEffNetwork()
    
    modulation = net.get_modulation_factor(m, phi)
    
    # Check output shape
    assert modulation.shape == (batch_size, 1)
    # Modulation must be positive (softplus output)
    assert torch.all(modulation > 0)


def test_deff_network_genomic_gradient(sample_inputs, batch_size):
    """Test computation of gradient w.r.t genomic input."""
    m, phi, _ = sample_inputs
    net = DEffNetwork()
    
    grad = net.get_genomic_gradient(m, phi)
    
    # Gradient should match dimension of phi
    assert grad.shape == (batch_size, D_GENOMIC)
    # Gradients should be non-zero since networks are randomly initialized
    assert not torch.allclose(grad, torch.zeros_like(grad))


def test_concentration_network_forward(batch_size):
    """Test that the auxiliary concentration network works."""
    xt = torch.randn(batch_size, 2)  # [x, t] inputs
    net = ConcentrationNetwork()
    
    C = net(xt)
    
    assert C.shape == (batch_size, 1)


def test_genopinn_trainer_instantiation():
    """Test trainer initialization without device issues."""
    trainer = GenoPINNTrainer(device="cpu")
    assert trainer.device.type == "cpu"
    assert trainer.d_eff_net is not None
    assert trainer.concentration_net is not None
