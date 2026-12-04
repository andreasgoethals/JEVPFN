"""Frozen text encoder Qwen3-Embedding-0.6B (1024 dimensions, last-token pooling, bounded chunks)."""

from decisionlift.models.embedders._spec import EmbedderPlugin

EMBEDDER = EmbedderPlugin(
    name="qwen3_embedding_0_6b",
    model="Qwen/Qwen3-Embedding-0.6B",
    revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    dimension=1024,
    pooling="last_nonpadding_token",
    order=3,
)
