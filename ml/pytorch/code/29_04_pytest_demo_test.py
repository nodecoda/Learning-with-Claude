import pytest
import torch
import torch.nn as nn

class TinyLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
    def forward(self, x):
        return self.fc(x)

def make_module():
    torch.manual_seed(0)
    return TinyLinear().eval()

def test_linear_matches_manual_matmul():
    module = make_module()
    x = torch.testing.make_tensor((3, 4), dtype=torch.float32, device="cpu")
    torch.testing.assert_close(module(x), x @ module.fc.weight.T + module.fc.bias)

@pytest.mark.parametrize("batch", [1, 4, 7])
def test_export_matches_eager(batch):
    module = make_module()
    x = torch.testing.make_tensor((batch, 4), dtype=torch.float32, device="cpu")
    ep = torch.export.export(module, (x,))
    with torch.inference_mode():
        torch.testing.assert_close(ep.module()(x), module(x))
def test_inference_tensor_cannot_be_saved_for_backward():
    with torch.inference_mode():
        inference_tensor = torch.ones(3)
    weight = torch.ones(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="Inference tensors cannot be saved for backward"):
        (weight * inference_tensor).sum().backward()
def test_assert_close_rejects_shape_broadcast():
    with pytest.raises(AssertionError, match="shape"):
        torch.testing.assert_close(torch.ones(2, 2), torch.ones(1))
    assert torch.allclose(torch.ones(2, 2), torch.ones(1))
