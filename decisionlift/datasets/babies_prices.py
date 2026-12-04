"""Baby Products (REG_TEXT_BABIES_PRICES): Babies R Us product prices."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_BABIES_PRICES',
                 'name': 'Baby Products',
                 'slug': 'multabench-babies-prices',
                 'version': 1,
                 'paper_summary': {'rows': 5085, 'text_columns': 4, 'non_text_columns': 8},
                 'text_columns': ['title', 'company_struct', 'company_free', 'colors'],
                 'sha256': {'data.csv': 'f758c32f293b4120a4c257e21c00a42afad36106a936ec0c8b1108f0e4431905',
                            'metadata.json': '4ddcf12a65a22f96ca0dbf92e2e93215b6dc26d626d3592a3dae11b048d0c178'},
                 'directory': '11_babies_prices'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'price',
             'task_type': 'regression',
             'dataset_display_name': 'Babies R Us product prices',
             'observation_unit': 'one baby-product listing',
             'target_display_name': 'listed baby-product price',
             'target_definition': 'listed baby-product price',
             'text_column_definitions': {'title': 'product title',
                                         'company_struct': 'company_struct: source company field; '
                                                           'extraction convention undocumented',
                                         'company_free': 'company_free: source company field; '
                                                         'extraction convention undocumented',
                                         'colors': 'listed product colors'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_CONSUMER_BABIES_R_US_PRICES.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '7a9ad5f2d657fcc0a65b3e57d7d1de002eea11f2666649f64fd4ef612e9eb4b5'}],
             'review_notes': ['The source annotation does not establish the currency or the '
                              'distinction between company_struct and company_free. No unsupported '
                              'expansion is sent.']}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=11,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='price',
)
