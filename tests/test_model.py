import pytest
import torch

from model import ChessNetwork


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_network_output_shapes(batch_size):
    model = ChessNetwork()
    x = torch.zeros(batch_size, 18, 8, 8, dtype=torch.float32)

    policy_logits, value = model(x)

    assert policy_logits.shape == (batch_size, 4672)
    assert value.shape == (batch_size, 1)
    assert torch.isfinite(policy_logits).all()
    assert torch.isfinite(value).all()
    assert torch.all(value >= -1.0)
    assert torch.all(value <= 1.0)


def test_network_supports_backpropagation():
    model = ChessNetwork()
    x = torch.randn(2, 18, 8, 8)

    policy_logits, value = model(x)
    loss = policy_logits.square().mean() + value.square().mean()
    loss.backward()

    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert gradients
    assert all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)


def test_network_rejects_wrong_input_shape():
    model = ChessNetwork()
    with pytest.raises(ValueError, match="Expected input shape"):
        model(torch.zeros(2, 18, 7, 8))


def test_network_rejects_integer_input():
    model = ChessNetwork()
    with pytest.raises(TypeError, match="floating-point"):
        model(torch.zeros(2, 18, 8, 8, dtype=torch.int64))


def test_network_can_move_to_cuda_when_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    model = ChessNetwork().cuda()
    x = torch.randn(2, 18, 8, 8, device="cuda")
    policy_logits, value = model(x)

    assert policy_logits.device.type == "cuda"
    assert value.device.type == "cuda"
def test_value_head_is_not_saturated_at_initialization():
    torch.manual_seed(42)

    model = ChessNetwork()
    model.eval()

    x = torch.randn(32, 18, 8, 8)

    with torch.no_grad():
        _, value = model(x)

    assert torch.all(torch.isfinite(value))
    assert torch.max(torch.abs(value)) < 0.5
