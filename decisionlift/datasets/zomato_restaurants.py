"""Zomato Restaurants (REG_TEXT_ZOMATO_RESTAURANTS): catalogued, outside the default suite (no reviewed semantics)."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_ZOMATO_RESTAURANTS',
                 'name': 'Zomato Restaurants',
                 'slug': 'multabench-zomato-restaurants',
                 'version': 1,
                 'paper_summary': {'rows': 41665, 'text_columns': 7, 'non_text_columns': 8},
                 'text_columns': ['address',
                                  'name',
                                  'phone',
                                  'dish_liked',
                                  'cuisines',
                                  'reviews_list',
                                  'menu_item'],
                 'sha256': {'data.csv': 'f4f22453ca71cb279425752d9c55ac7048e89caf82a12f6598d9da09ce65ba51',
                            'metadata.json': '1a8c71c2a2f393503364760d665c9c3c038a24c3bc33f6c48aca6516c8fd0a64'},
                 'directory': '20_zomato_restaurants'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = None

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=20,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='rate',
)
