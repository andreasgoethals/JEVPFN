"""Frozen text encoder E5-large-v2 (1024 dimensions, mean pooling)."""

from decisionlift.models.embedders._spec import EmbedderPlugin

EMBEDDER = EmbedderPlugin(
    name="e5_large_v2",
    model="intfloat/e5-large-v2",
    revision="f169b11e22de13617baa190a028a32f3493550b6",
    dimension=1024,
    pooling="attention_mask_mean",
    order=2,
)
