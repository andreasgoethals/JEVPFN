"""SciMagojr Impact (REG_TEXT_SCIMAGOJR_IMPACT): SCImago journal H-index."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_SCIMAGOJR_IMPACT',
                 'name': 'SciMagojr Impact',
                 'slug': 'multabench-scimagojr-impact',
                 'version': 1,
                 'paper_summary': {'rows': 31136, 'text_columns': 10, 'non_text_columns': 12},
                 'text_columns': ['Title',
                                  'Issn',
                                  'SJR',
                                  'Citations / Doc  (2years)',
                                  'Ref  / Doc ',
                                  'Country',
                                  'Publisher',
                                  'Coverage',
                                  'Categories',
                                  'Areas'],
                 'sha256': {'data.csv': '182afb7a0c81040fc7828dca120fb51d7abe5f822a004dd4b52d2ed0dd6d0470',
                            'metadata.json': '98843b793f836439871839b6a1b64c99d7962f89987212863e9659e33d3ab8d6'},
                 'directory': '17_scimagojr_impact'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'H index',
             'task_type': 'regression',
             'dataset_display_name': 'SCImago journal H-index',
             'observation_unit': 'one academic-journal record',
             'target_display_name': 'journal H-index',
             'target_definition': 'journal H-index',
             'text_column_definitions': {'Title': 'journal title',
                                         'Issn': 'International Standard Serial Number identifiers',
                                         'SJR': 'SCImago Journal Rank indicator, stored as text',
                                         'Citations / Doc  (2years)': 'citations per document over '
                                                                      'two years, stored as text',
                                         'Ref  / Doc ': 'references per document, stored as text',
                                         'Country': 'journal country',
                                         'Publisher': 'publisher',
                                         'Coverage': 'publication coverage years',
                                         'Categories': 'subject categories',
                                         'Areas': 'subject areas'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_PROFESSIONAL_SCIMAGOJR_ACADEMIC_IMPACT.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '840a9dc2c05a485dc62095d4f8c8b923b4b5c5d4c1465bbbd02a0adc447f3095'}],
             'review_notes': [],
             'target_unit': 'journal H-index'}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=17,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='H index',
)
