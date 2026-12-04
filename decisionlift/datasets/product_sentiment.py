"""Product Sentiment (MUL_TEXT_PRODUCT_SENTIMENT): MachineHack product-review sentiment."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'MUL_TEXT_PRODUCT_SENTIMENT',
                 'name': 'Product Sentiment',
                 'slug': 'multabench-product-sentiment',
                 'version': 1,
                 'paper_summary': {'rows': 5091, 'text_columns': 1, 'non_text_columns': 1},
                 'text_columns': ['Product_Description'],
                 'sha256': {'data.csv': '8a75a9880a5a1a619b16622c7f8f257ff8d19fde9b02864bf0059d5b0a8c2bb7',
                            'metadata.json': 'db78538f386c3eed11df6c9110fbd8de30c9f7c72311ff85ee6811fd75bfde13'},
                 'directory': '06_product_sentiment'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Sentiment',
             'task_type': 'multiclass_classification',
             'dataset_display_name': 'MachineHack product-review sentiment',
             'observation_unit': 'one user product review',
             'target_display_name': 'sentiment expressed in the product review',
             'target_definition': 'sentiment expressed in the product review',
             'text_column_definitions': {'Product_Description': 'user-written product review, not '
                                                                'a product specification'},
             'classes': [{'value': 'Cannot Say', 'description': 'sentiment cannot be determined'},
                         {'value': 'Negative', 'description': 'negative sentiment'},
                         {'value': 'No Sentiment', 'description': 'no sentiment expressed'},
                         {'value': 'Positive', 'description': 'positive sentiment'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/MUL_TEXT_CONSUMER_PRODUCT_SENTIMENT.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': 'c278cba8ae2cf15096c2556a343292635cf7d9b7689b3353c364009dc84b42dd'}],
             'review_notes': ['Cannot Say and No Sentiment remain separate source classes; no new '
                              'annotation rules are invented.']}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=6,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='multiclass_classification',
    target='Sentiment',
)
