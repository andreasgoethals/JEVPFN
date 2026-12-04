"""Mercari Marketplace (REG_TEXT_MERCARI_MARKETPLACE): Mercari marketplace listing prices."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_MERCARI_MARKETPLACE',
                 'name': 'Mercari Marketplace',
                 'slug': 'multabench-mercari-marketplace',
                 'version': 1,
                 'paper_summary': {'rows': 100000, 'text_columns': 6, 'non_text_columns': 3},
                 'text_columns': ['name',
                                  'category_name',
                                  'brand_name',
                                  'item_description',
                                  'cat2',
                                  'cat3'],
                 'sha256': {'data.csv': '4cb2e4e85cb0c2bef788e929c4407e7bdb6c13dea0be89eada7b51d1caa2b30d',
                            'metadata.json': '5623f451a7c04e05dd452646220a5110b69351343136e53700b480f91897769e'},
                 'directory': '14_mercari_marketplace'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'log_price',
             'task_type': 'regression',
             'dataset_display_name': 'Mercari marketplace listing prices',
             'observation_unit': 'one item listing on Mercari',
             'target_display_name': 'natural logarithm of one plus item price',
             'target_definition': 'natural logarithm of one plus item price',
             'text_column_definitions': {'name': 'item title',
                                         'category_name': 'full hierarchical category path',
                                         'brand_name': 'brand name',
                                         'item_description': 'seller item description',
                                         'cat2': 'second level of the category path',
                                         'cat3': 'third level of the category path'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_CONSUMER_MERCARI_ONLINE_MARKETPLACE.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': 'ca0e3b63b00fb1b979e536007968ca6ff794425a58be26c04a07d73cd3dd80b9'},
                         {'url': 'https://github.com/sxjscience/automl_multimodal_benchmark/blob/77edc53ef7e8a91ea4cfdaa336b353af66e3db00/multimodal_text_benchmark/scripts/data_processing/process_mercari_price_suggestion.py',
                          'evidence': 'Creates cat1/cat2/cat3 from the slash-delimited category '
                                      'path and log_price = np.log(price + 1).'}],
             'review_notes': [],
             'target_unit': 'ln(original price + 1)'}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=14,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='log_price',
)
