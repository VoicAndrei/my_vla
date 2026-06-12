from collections import deque

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoModelForImageTextToText

from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

from ..pretrained import PreTrainedPolicy
from .configuration_my_vla import MyVlaConfig


def resize_with_pad(img: Tensor, width: int, height: int, pad_value: float = 0.0) -> Tensor:
    """Resize (B,C,H,W) preserving aspect ratio, then pad (left/top) to (height, width)."""
    if img.ndim != 4:
        raise ValueError(f"(B,C,H,W) expected, got {tuple(img.shape)}")
    cur_h, cur_w = img.shape[2:]
    ratio = max(cur_w / width, cur_h / height)
    rh, rw = int(cur_h / ratio), int(cur_w / ratio)
    resized = F.interpolate(img, size=(rh, rw), mode="bilinear", align_corners=False)
    pad_h = max(0, height - rh)
    pad_w = max(0, width - rw)
    return F.pad(resized, (pad_w, 0, pad_h, 0), value=pad_value)


class MyVlaBackbone(nn.Module):
    """Frozen SmolVLM2-500M used purely as a feature extractor.

    Feature path: vision_model -> connector (64 tokens/cam) -> concat with
    text embeds -> text_model.
    """

    def __init__(self, config: MyVlaConfig):
        super().__init__()
        self.config = config
        vlm = AutoModelForImageTextToText.from_pretrained(
            config.vlm_model_name,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self.inner = vlm.model  # SmolVLMModel: vision_model + connector + text_model
        if config.num_vlm_layers and config.num_vlm_layers > 0:
            self.inner.text_model.layers = self.inner.text_model.layers[: config.num_vlm_layers]
        self.hidden_size = self.inner.config.text_config.hidden_size
        for p in self.inner.parameters():
            p.requires_grad = False
        self.inner.eval()

    def train(self, mode: bool = True):
        # keep the frozen backbone in eval regardless of outer train() calls
        super().train(mode)
        self.inner.eval()
        return self

    @torch.no_grad()
    def _image_tokens(self, image: Tensor) -> Tensor:
        img = resize_with_pad(image, *self.config.resize_imgs_with_padding, pad_value=0.0)
        img = img * 2.0 - 1.0  # [0,1] -> [-1,1] for SigLIP
        vh = self.inner.vision_model(pixel_values=img).last_hidden_state  # (B, 1024, 768)
        return self.inner.connector(vh)  # (B, 64, hidden)

    @torch.no_grad()
    def forward(self, images: list[Tensor], lang_tokens: Tensor, lang_mask: Tensor):
        img_tok = torch.cat([self._image_tokens(im) for im in images], dim=1)
        txt_emb = self.inner.text_model.get_input_embeddings()(lang_tokens)
        fused = torch.cat([img_tok, txt_emb], dim=1)
        img_mask = torch.ones(img_tok.shape[:2], dtype=lang_mask.dtype, device=fused.device)
        mask = torch.cat([img_mask, lang_mask], dim=1)
        out = self.inner.text_model(
            inputs_embeds=fused, attention_mask=mask, output_hidden_states=False
        )
        return out.last_hidden_state, mask


class MyVlaDecoderLayer(nn.Module):
    """DETR/ACT-style decoder layer: the learned query positional embedding is added
    to the queries at EVERY layer (self- and cross-attention), so the K queries stay
    distinct instead of collapsing to a single shared output."""

    def __init__(self, d: int, nhead: int, dim_ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: Tensor, memory: Tensor, query_pos: Tensor, memory_key_padding_mask=None) -> Tensor:
        q = k = x + query_pos
        sa, _ = self.self_attn(q, k, value=x)
        x = self.norm1(x + self.dropout(sa))
        ca, _ = self.cross_attn(
            query=x + query_pos, key=memory, value=memory, key_padding_mask=memory_key_padding_mask
        )
        x = self.norm2(x + self.dropout(ca))
        ff = self.linear2(self.dropout(self.act(self.linear1(x))))
        x = self.norm3(x + self.dropout(ff))
        return x


class MyVlaActionHead(nn.Module):
    """Deterministic ACT-style decoder: K learned queries cross-attend to backbone
    features (+ a state token) and regress an action chunk in one forward pass."""

    def __init__(self, config: MyVlaConfig, feat_dim: int, state_dim: int, action_dim: int):
        super().__init__()
        self.config = config
        d = config.dim_model
        self.feat_proj = nn.Linear(feat_dim, d)
        self.state_proj = nn.Linear(state_dim, d)
        self.query_embed = nn.Embedding(config.chunk_size, d)
        self.layers = nn.ModuleList(
            [
                MyVlaDecoderLayer(d, config.n_heads, config.dim_feedforward, config.dropout)
                for _ in range(config.n_decoder_layers)
            ]
        )
        # The final projection sees BOTH the decoded context and the raw query
        # positional embedding (skip-connection), so each timestep's identity has a
        # short, strong gradient path to its predicted action.
        self.action_proj = nn.Linear(2 * d, action_dim)

    def forward(self, feats: Tensor, feat_mask: Tensor, state: Tensor) -> Tensor:
        b = feats.shape[0]
        memory = self.feat_proj(feats)  # (B, S, d)
        state_tok = self.state_proj(state).unsqueeze(1)  # (B, 1, d)
        memory = torch.cat([state_tok, memory], dim=1)  # prepend state token
        state_mask = torch.ones(b, 1, dtype=feat_mask.dtype, device=feats.device)
        full_mask = torch.cat([state_mask, feat_mask], dim=1)
        key_padding = full_mask == 0  # True where padded
        query_pos = self.query_embed.weight.unsqueeze(0).expand(b, -1, -1)  # (B, K, d)
        x = torch.zeros_like(query_pos)  # DETR-style zero-initialized queries
        for layer in self.layers:
            x = layer(x, memory, query_pos, memory_key_padding_mask=key_padding)
        return self.action_proj(torch.cat([x, query_pos], dim=-1))  # (B, K, action_dim)


class MyVlaPolicy(PreTrainedPolicy):
    config_class = MyVlaConfig
    name = "my_vla"

    def __init__(self, config: MyVlaConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.backbone = MyVlaBackbone(config)
        action_dim = config.action_feature.shape[0]
        state_dim = config.robot_state_feature.shape[0]
        self.head = MyVlaActionHead(
            config, feat_dim=self.backbone.hidden_size, state_dim=state_dim, action_dim=action_dim
        )
        self.reset()

    def get_optim_params(self) -> dict:
        return [p for p in self.parameters() if p.requires_grad]

    def reset(self):
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

    def _features(self, batch):
        images = [batch[k] for k in self.config.image_features]
        return self.backbone(images, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK])

    def _predict(self, batch):
        feats, mask = self._features(batch)
        return self.head(feats, mask, batch[OBS_STATE])

    def forward(self, batch):
        actions_hat = self._predict(batch)
        abs_err = F.l1_loss(batch[ACTION], actions_hat, reduction="none")
        valid = ~batch["action_is_pad"].unsqueeze(-1)
        num_valid = valid.sum() * abs_err.shape[-1]
        l1 = (abs_err * valid).sum() / num_valid.clamp_min(1)
        return l1, {"l1_loss": l1.item()}

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        self.eval()
        return self._predict(batch)

    @torch.no_grad()
    def select_action(self, batch, **kwargs):
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()
