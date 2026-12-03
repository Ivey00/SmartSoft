"""Architecture, optimization, and portable checkpoint regression tests."""
import pytest
import torch
from config import TrainingConfig, setup
from model import LSTMRegressor, ModelConfig

@pytest.mark.parametrize('features',[14,18])
def test_forward_backward_and_update(features):
    setup(TrainingConfig())
    model = LSTMRegressor(ModelConfig(features))
    x = torch.randn(8,24,features)
    before = model.first.weight_ih_l0.detach().clone()
    optimizer = torch.optim.Adam(model.parameters())
    prediction = model(x)
    assert prediction.shape == (8,)
    prediction.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(before,model.first.weight_ih_l0)

def test_dropout_and_serialization(tmp_path):
    setup(TrainingConfig())
    model = LSTMRegressor(ModelConfig(14)); x = torch.randn(4,24,14)
    model.train(); assert not torch.equal(model(x),model(x))
    model.eval(); expected = model(x)
    assert torch.equal(expected,model(x))
    path = tmp_path/'model.pt'
    torch.save(dict(configuration=model.configuration(),state_dict=model.state_dict()),path)
    state = torch.load(path,map_location='cpu',weights_only=True)
    restored = LSTMRegressor(ModelConfig(**state['configuration'])); restored.load_state_dict(state['state_dict']); restored.eval()
    assert torch.equal(expected,restored(x))

@pytest.mark.parametrize('shape',[(2,14),(2,0,14),(2,24,18)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError): LSTMRegressor(ModelConfig(14))(torch.zeros(shape))

def test_nonfinite_input():
    with pytest.raises(ValueError): LSTMRegressor(ModelConfig(14))(torch.full((2,24,14),float('nan')))

def test_small_regression_learns():
    setup(TrainingConfig())
    x = torch.randn(64,6,2); y = .5*x[:,-1,0] - x[:,-1,1]
    model = LSTMRegressor(ModelConfig(2,16,8,8,0)); optimizer = torch.optim.Adam(model.parameters(),lr=.02)
    initial = torch.nn.functional.mse_loss(model(x),y).item()
    for _ in range(120):
        optimizer.zero_grad(); loss = torch.nn.functional.mse_loss(model(x),y); loss.backward(); optimizer.step()
    assert loss.item() < initial * .1

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda():
    model = LSTMRegressor(ModelConfig(18)).cuda()
    assert model(torch.randn(2,24,18,device='cuda')).shape == (2,)
