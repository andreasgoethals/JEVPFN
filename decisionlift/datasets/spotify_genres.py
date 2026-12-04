"""Spotify Genres (MUL_TEXT_SPOTIFY_GENRES): catalogued, outside the default suite (no reviewed semantics)."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'MUL_TEXT_SPOTIFY_GENRES',
                 'name': 'Spotify Genres',
                 'slug': 'multabench-spotify-genres',
                 'version': 1,
                 'paper_summary': {'rows': 114000, 'text_columns': 3, 'non_text_columns': 15},
                 'text_columns': ['artists', 'album_name', 'track_name'],
                 'sha256': {'data.csv': '4adab89484c14fb7784dca2bea1725efa5bab39706e0204ab17f98c2c31c4961',
                            'metadata.json': '49211f8a65cbec1c9f66d233592852830c403ff0b877d4a03fe7514abee7056b'},
                 'directory': '07_spotify_genres'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = None

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=7,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='multiclass_classification',
    target='track_genre',
)
