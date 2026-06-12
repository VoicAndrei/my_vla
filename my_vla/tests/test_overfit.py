import torch

from lerobot.policies.my_vla.modeling_my_vla import MyVlaPolicy
from lerobot.policies.my_vla.tests.test_policy import build_cfg, fake_batch


def test_overfits_single_batch():
    """The head must be able to fit a smooth, time-varying action chunk (what real
    teleop demos look like). i.i.d. noise is deliberately NOT used: it is pathological
    and unrepresentative. This gate caught a real query-collapse bug during development.
    """
    torch.manual_seed(0)
    policy = MyVlaPolicy(build_cfg()).to("cuda").train()
    batch = fake_batch(b=2)
    # smooth per-joint sinusoid over the 50 timesteps — a realistic, learnable trajectory
    t = torch.arange(50, device="cuda").float()
    freqs = torch.linspace(0.1, 0.5, 6, device="cuda")
    batch["action"] = torch.sin(t[None, :, None] * freqs[None, None, :]).expand(2, 50, 6).contiguous()

    opt = torch.optim.AdamW(policy.get_optim_params(), lr=2e-3)
    first = None
    last = None
    for _ in range(300):
        loss, _ = policy.forward(batch)
        if first is None:
            first = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = loss.item()
    print(f"overfit loss: {first:.4f} -> {last:.4f}")
    assert last < first * 0.2  # loss collapses on a fixed, learnable batch
