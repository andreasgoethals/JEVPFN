"""The framework core: interfaces, plug-in discovery, versions/provenance and shared utilities.

Imports nothing else in `decisionlift`: every other package depends on it, never the reverse.
Heavy libraries (torch, vllm, transformers) are never imported at module top level here.
"""
