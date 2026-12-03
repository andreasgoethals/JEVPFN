"""Frozen text encoder E5-small-v2 (384 dimensions, mean pooling)."""

from src.models.encoders._spec import EncoderPlugin

ENCODER = EncoderPlugin(
    name="e5_small_v2",
    model="intfloat/e5-small-v2",
    revision="ffb93f3bd4047442299a41ebb6fa998a38507c52",
    dimension=384,
    pooling="attention_mask_mean",
    order=1,
)
