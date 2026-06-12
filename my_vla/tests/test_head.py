import torch

from lerobot.policies.my_vla.configuration_my_vla import MyVlaConfig
from lerobot.policies.my_vla.modeling_my_vla import MyVlaActionHead


def test_head_output_shape():
    cfg = MyVlaConfig()
    head = MyVlaActionHead(cfg, feat_dim=960, state_dim=6, action_dim=6).to("cuda")
    feats = torch.rand(4, 70, 960, device="cuda")
    mask = torch.ones(4, 70, dtype=torch.long, device="cuda")
    state = torch.rand(4, 6, device="cuda")
    out = head(feats, mask, state)
    assert out.shape == (4, cfg.chunk_size, 6)


def test_head_is_trainable():
    cfg = MyVlaConfig()
    head = MyVlaActionHead(cfg, feat_dim=960, state_dim=6, action_dim=6)
    assert any(p.requires_grad for p in head.parameters())
