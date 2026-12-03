"""Hardware-independent benchmarking of decision models as tabular text features.

Interfaces (`interfaces`), plug-in discovery (`registry`), tasks and questions, per-dataset
SQLite stores, feature extraction, behaviour protocols and utility evaluation. It never
imports the study (`src.A`, `src.B`, `src.stages`), reporting or a hardware platform; it
reaches the platform only through `src.benchmark.platform`.
"""
