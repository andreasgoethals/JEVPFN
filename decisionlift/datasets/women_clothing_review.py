"""Women's Clothing (MUL_TEXT_WOMEN_CLOTHING_REVIEW): Women's e-commerce clothing reviews."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'MUL_TEXT_WOMEN_CLOTHING_REVIEW',
                 'name': "Women's Clothing",
                 'slug': 'multabench-women-clothing-review',
                 'version': 1,
                 'paper_summary': {'rows': 18788, 'text_columns': 2, 'non_text_columns': 8},
                 'text_columns': ['Title', 'Review Text'],
                 'sha256': {'data.csv': 'b6e8282316d670df1d53f3679db5da6001030955a109d319f8354360f4fe3fa3',
                            'metadata.json': 'b1c67237bd9757abf3bf197d7a395d0ca347069c22751458860ca5a079e433a3'},
                 'directory': '10_women_clothing_review'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Rating',
             'task_type': 'multiclass_classification',
             'dataset_display_name': "Women's e-commerce clothing reviews",
             'observation_unit': 'one customer review of a clothing item',
             'target_display_name': 'customer rating of the clothing item',
             'target_definition': 'customer rating of the clothing item',
             'text_column_definitions': {'Title': 'review headline', 'Review Text': 'review body'},
             'classes': [{'value': 1, 'description': 'rating 1 of 5, worst'},
                         {'value': 2, 'description': 'rating 2 of 5'},
                         {'value': 3, 'description': 'rating 3 of 5'},
                         {'value': 4, 'description': 'rating 4 of 5'},
                         {'value': 5, 'description': 'rating 5 of 5, best'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/MUL_TEXT_CONSUMER_WOMEN_ECOMMERCE_CLOTHING_REVIEW.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': 'ae0bdf9ad68908226d294d8b4c7771ae8638be130c1d03e80122724080e35a9e'},
                         {'url': 'https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews',
                          'evidence': 'Original data card defines Rating as product score, 1 worst '
                                      'to 5 best.'}],
             'review_notes': []}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=10,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='multiclass_classification',
    target='Rating',
)
