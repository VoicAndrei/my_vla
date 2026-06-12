from dataclasses import dataclass, field

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig


@PreTrainedConfig.register_subclass("my_vla")
@dataclass
class MyVlaConfig(PreTrainedConfig):
    # I/O structure
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    # Images are normalized inside the VLM path, so the processor leaves them alone (IDENTITY).
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Frozen backbone
    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    num_vlm_layers: int = 16  # trim the text tower to the first N layers; 0 = keep all
    resize_imgs_with_padding: tuple[int, int] = (512, 512)
    load_vlm_weights: bool = True  # MUST be True to get pretrained SmolVLM weights
    max_state_dim: int = 32

    # Language tokenization (mirrors SmolVLA)
    tokenizer_max_length: int = 48
    pad_language_to: str = "longest"

    # Action head (the contribution)
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 2048
    n_decoder_layers: int = 4
    dropout: float = 0.1

    # Inference
    temporal_ensemble_coeff: float | None = None

    # Optim preset
    optimizer_lr: float = 1e-4
    optimizer_weight_decay: float = 1e-4

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps must be <= chunk_size")
        if self.n_obs_steps != 1:
            raise ValueError("my_vla only supports n_obs_steps=1")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay)

    def get_scheduler_preset(self):
        return None

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("my_vla requires at least one camera image input.")

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None
