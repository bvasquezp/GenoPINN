"""
Unit tests for the physical constraints (Fick's Second Law) in GenoPINN.
"""

import pytest
import torch

from genopinn.physics.fick import FickResidual, ConcentrationNetwork
from genopinn.config import PINN_CONFIG


@pytest.fixture
def batch_size():
    return 32


@pytest.fixture
def physics_module():
    return FickResidual(membrane_thickness=PINN_CONFIG.membrane_thickness_cm)


@pytest.fixture
def concentration_net():
    return ConcentrationNetwork()


def test_fick_residual_computation(physics_module, concentration_net, batch_size):
    """Test that the Fick's Law residual computation runs and tracks gradients correctly."""
    # Synthetic collocation points (x, t)
    x = torch.rand(batch_size, 1) * physics_module.L
    t = torch.rand(batch_size, 1) * 3600.0  # seconds
    
    # Synthetic D_eff
    d_eff = torch.rand(batch_size, 1) * 1e-6
    
    # Compute residual
    residual = physics_module.compute_residual(concentration_net, x, t, d_eff)
    
    # Output should correspond to the shape of the collocation points
    assert residual.shape == (batch_size, 1)
    
    # Verify that gradients are intact for the residual 
    # (they will be needed for backprop when training)
    assert residual.requires_grad


def test_sample_collocation_points(physics_module):
    """Test Latin Hypercube Sampling of boundary points."""
    n_points = 500
    x, t = physics_module.sample_collocation_points(n_points=n_points)
    
    assert x.shape == (n_points, 1)
    assert t.shape == (n_points, 1)
    
    # Ensure variables have requires_grad=True
    assert x.requires_grad
    assert t.requires_grad
    
    # Ensure they are within physical bounds
    assert torch.all(x >= 0.0) and torch.all(x <= physics_module.L)
    assert torch.all(t >= 0.0)


def test_sample_boundary_points(physics_module):
    """Test boundary point sampling for standard conditions."""
    n_points = 100
    points_dict = physics_module.sample_boundary_points(n_points=n_points)
    
    # Check all expected boundary keys are present
    assert set(points_dict.keys()) == {"donor", "receptor", "initial"}
    
    # Donor check (x = 0)
    assert torch.allclose(points_dict["donor"]["x"], torch.zeros(n_points, 1))
    
    # Receptor check (x = L)
    assert torch.allclose(points_dict["receptor"]["x"], torch.full((n_points, 1), physics_module.L))
    
    # Initial condition check (t = 0)
    assert torch.allclose(points_dict["initial"]["t"], torch.zeros(n_points, 1))
