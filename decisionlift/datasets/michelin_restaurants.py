"""Michelin Guide (MUL_TEXT_MICHELIN_RESTAURANTS): MICHELIN Guide restaurant distinctions."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'MUL_TEXT_MICHELIN_RESTAURANTS',
                 'name': 'Michelin Guide',
                 'slug': 'multabench-michelin-restaurants',
                 'version': 1,
                 'paper_summary': {'rows': 18843, 'text_columns': 6, 'non_text_columns': 5},
                 'text_columns': ['Name',
                                  'Address',
                                  'Location',
                                  'Cuisine',
                                  'FacilitiesAndServices',
                                  'Description'],
                 'sha256': {'data.csv': 'e17db42d03a76d467a0fe29ce7ac0484a2dfda5880725947a3d4715219058b69',
                            'metadata.json': '0ff22a192e4652525e38eacb0bc4b2971da01caf23dfb69945fab8634c83c55f'},
                 'directory': '05_michelin_restaurants'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Award',
             'task_type': 'multiclass_classification',
             'dataset_display_name': 'MICHELIN Guide restaurant distinctions',
             'observation_unit': 'one restaurant listed in the MICHELIN Guide',
             'target_display_name': 'MICHELIN culinary distinction',
             'target_definition': 'MICHELIN culinary distinction',
             'text_column_definitions': {'Name': 'restaurant name',
                                         'Address': 'street address',
                                         'Location': 'location',
                                         'Cuisine': 'cuisine types',
                                         'FacilitiesAndServices': 'listed facilities and services',
                                         'Description': 'restaurant description'},
             'classes': [{'value': '1 Star',
                          'description': 'one MICHELIN star: consistently high-quality cooking'},
                         {'value': '2 Stars',
                          'description': 'two MICHELIN stars: refined cooking worth a detour'},
                         {'value': '3 Stars',
                          'description': 'three MICHELIN stars: exceptional cooking worth a '
                                         'dedicated trip'},
                         {'value': 'Bib Gourmand',
                          'description': 'Bib Gourmand: good cooking at a good price'},
                         {'value': 'Selected Restaurants',
                          'description': 'selected by MICHELIN, without a star or Bib Gourmand '
                                         'distinction'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/MUL_TEXT_FOOD_MICHELIN_GUIDE_RESTAURANTS.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '4e2baa49138375e52c3fbd01c640ade819b38492de426011a0dfb953a06e7326'},
                         {'url': 'https://guide.michelin.com/us/en/article/features/the-michelin-guide-101',
                          'evidence': 'MICHELIN defines its stars, Bib Gourmand and selected '
                                      'restaurants.'}],
             'review_notes': []}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=5,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='multiclass_classification',
    target='Award',
)
