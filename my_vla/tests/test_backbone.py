import torch

from lerobot.policies.my_vla.configuration_my_vla import MyVlaConfig
from lerobot.policies.my_vla.modeling_my_vla import MyVlaBackbone


def test_backbone_is_frozen_and_returns_features():
    cfg = MyVlaConfig(num_vlm_layers=2)  # tiny for the test
    bb = MyVlaBackbone(cfg).to("cuda").eval()

    # every backbone parameter must be frozen
    assert all(not p.requires_grad for p in bb.parameters())

    images = [torch.rand(2, 3, 512, 512, device="cuda")]  # one camera
    lang_tokens = torch.randint(0, 100, (2, 8), device="cuda")
    lang_mask = torch.ones(2, 8, dtype=torch.long, device="cuda")

    feats, mask = bb(images, lang_tokens, lang_mask)
    assert feats.ndim == 3 and feats.shape[0] == 2  # (B, seq, hidden)
    assert feats.shape[-1] == bb.hidden_size
    assert mask.shape == feats.shape[:2]
    # one camera -> 64 image tokens + 8 language tokens
    assert feats.shape[1] == 64 + 8
