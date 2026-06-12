import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.my_vla.configuration_my_vla import MyVlaConfig
from lerobot.policies.my_vla.modeling_my_vla import MyVlaPolicy
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)


def build_cfg():
    cfg = MyVlaConfig(num_vlm_layers=2, n_decoder_layers=2)
    cfg.input_features = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
    }
    cfg.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
    return cfg


def fake_batch(b=2):
    return {
        "observation.images.top": torch.rand(b, 3, 480, 640, device="cuda"),
        OBS_STATE: torch.rand(b, 6, device="cuda"),
        OBS_LANGUAGE_TOKENS: torch.randint(0, 100, (b, 8), device="cuda"),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(b, 8, dtype=torch.long, device="cuda"),
        ACTION: torch.rand(b, 50, 6, device="cuda"),
        "action_is_pad": torch.zeros(b, 50, dtype=torch.bool, device="cuda"),
    }


def test_forward_returns_scalar_loss():
    policy = MyVlaPolicy(build_cfg()).to("cuda")
    loss, info = policy.forward(fake_batch())
    assert loss.ndim == 0 and "l1_loss" in info


def test_predict_action_chunk_shape():
    policy = MyVlaPolicy(build_cfg()).to("cuda")
    chunk = policy.predict_action_chunk(fake_batch())
    assert chunk.shape == (2, 50, 6)


def test_select_action_queue():
    policy = MyVlaPolicy(build_cfg()).to("cuda")
    policy.reset()
    a1 = policy.select_action(fake_batch(b=1))
    assert a1.shape == (1, 6)
    # queue now holds n_action_steps-1 actions; next call must not re-query
    assert len(policy._action_queue) == policy.config.n_action_steps - 1
