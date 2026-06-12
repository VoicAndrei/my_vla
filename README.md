# my_vla: a compact vision-language-action policy for the SO-101 arm

`my_vla` is a small VLA policy for [LeRobot](https://github.com/huggingface/lerobot):
a frozen [SmolVLM2-500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
vision-language backbone with a custom ACT-style transformer-decoder action head on top.
50 learned query tokens cross-attend to the backbone's image/language tokens and a projected
robot-state token, and regress a 50-step action chunk by direct L1 regression in a single
forward pass, with no iterative denoising or flow matching at inference time.

- **17.3M trainable parameters** out of 320M total (the backbone stays frozen).
- **37.4 Hz** chunk-query rate offline on an RTX 4090 (~3x faster than SmolVLA's
  ~10-step flow-matching expert at 12.7 Hz); sustains a 25 fps real-robot control loop.
- Trained and evaluated on a real [SO-101](https://github.com/TheRobotStudio/SO-ARM100)
  low-cost arm on a two-instruction cube-sorting task.

![architecture](assets/fig_architecture.png)

## Scope

`my_vla` was built to study what language conditioning buys at small data scale
(130 teleoperated episodes, one embodiment). The headline finding is negative but
instructive: at this scale, language input measurably modulates behavior but does not
produce reliable instruction grounding, and language-blind baselines (ACT, Diffusion
Policy) beat both VLAs on raw manipulation. The speed advantage is real; treat the
grounding as a research baseline, not a capability claim.

![efficiency](assets/fig_efficiency.png)

## Installation

`my_vla` is a standard LeRobot policy package, developed against **LeRobot 0.5.2**.

1. Copy the package into your LeRobot source tree:

   ```bash
   cp -R my_vla <path-to-lerobot>/src/lerobot/policies/my_vla
   ```

2. Register it at startup by adding one import to
   `<path-to-lerobot>/src/lerobot/policies/factory.py`, alongside the existing
   `from .act.configuration_act import ACTConfig`:

   ```python
   from .my_vla.configuration_my_vla import MyVlaConfig  # noqa: F401
   ```

   (The `@PreTrainedConfig.register_subclass("my_vla")` decorator does the rest.)

3. Verify:

   ```bash
   python -m pytest src/lerobot/policies/my_vla/tests -q
   ```

## Training

Train on the public 130-episode SO-101 dataset
([`VoicAndrei/so101_cube_bucket_130`](https://huggingface.co/datasets/VoicAndrei/so101_cube_bucket_130))
or your own LeRobot dataset:

```bash
lerobot-train \
  --policy.type=my_vla \
  --dataset.repo_id=VoicAndrei/so101_cube_bucket_130 \
  --batch_size=32 --steps=40000 \
  --output_dir=outputs/train/my_vla
```

The reference models were trained on a single RTX 4090 (24 GB). No camera `rename_map`
is needed; the policy consumes the dataset's image keys directly.

## Running on a robot

Evaluation uses `lerobot-rollout` (the policy drives the arm; stay present):

```bash
lerobot-rollout \
  --strategy.type=episodic \
  --policy.path=outputs/train/my_vla/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --robot.type=so101_follower --robot.port=<port> --robot.id=<id> \
  --robot.cameras="{ top: {type: opencv, index_or_path: <dev>, width: 640, height: 480, fps: 25}, wrist: {type: opencv, index_or_path: <dev>, width: 640, height: 480, fps: 25}}" \
  --dataset.repo_id=<you>/eval_my_vla --dataset.single_task="Put the green cubes in the bucket" \
  --dataset.num_episodes=10 --dataset.fps=25 --dataset.episode_time_s=30 \
  --dataset.push_to_hub=false
```

## Implementation notes

- `configuration_my_vla.py`: `MyVlaConfig` with the frozen-backbone settings (first 16 of
  32 SmolLM2 layers), head dimensions (512-d, 8 heads, 4 decoder layers), chunk size 50.
- `modeling_my_vla.py`: `MyVlaPolicy` with the backbone feature tap, decoder head, L1
  loss, and an action-queue `select_action` for receding-horizon control.
- `processor_my_vla.py`: pre/post processors (mean-std for state/action, identity for
  images, SmolVLA-style language tokenization).
- `tests/`: registration, backbone shapes, head shapes/loss, policy API, and an
  overfit-one-batch sanity gate.

One known failure mode is documented and fixed: without per-query positional re-injection
(DETR-style), the decoder queries collapse to a single constant action across the chunk.
See `modeling_my_vla.py` for the fix.

## Checkpoint and dataset

A trained checkpoint release is planned. The 130-episode two-task dataset is already
public: [VoicAndrei/so101_cube_bucket_130](https://huggingface.co/datasets/VoicAndrei/so101_cube_bucket_130).

## License

Apache-2.0 (matching LeRobot and the dataset).
