"""Book Readability (REG_TEXT_BOOK_READABILITY): CLEAR passage readability."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_BOOK_READABILITY',
                 'name': 'Book Readability',
                 'slug': 'multabench-book-readability',
                 'version': 1,
                 'paper_summary': {'rows': 4724, 'text_columns': 6, 'non_text_columns': 24},
                 'text_columns': ['Author',
                                  'Title',
                                  'Anthology',
                                  'URL',
                                  'Excerpt',
                                  'British Words'],
                 'sha256': {'data.csv': '7b0e17412d03283b553921613ee3f7b62c9e629104ea4106cc8daf6ca3157a1d',
                            'metadata.json': 'd50da294b2fcc52603777c26fa08f2780227b520b9a6c07f2715421d0499e999'},
                 'directory': '13_book_readability'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'New Dale Chall Readability Formula',
             'task_type': 'regression',
             'dataset_display_name': 'CLEAR passage readability',
             'observation_unit': 'one reading passage in the CLEAR corpus',
             'target_display_name': 'New Dale-Chall reading-difficulty score',
             'target_definition': 'New Dale-Chall reading-difficulty score',
             'text_column_definitions': {'Author': 'passage author',
                                         'Title': 'passage title',
                                         'Anthology': 'source anthology',
                                         'URL': 'source URL',
                                         'Excerpt': 'reading passage',
                                         'British Words': 'British Words: original CLEAR field; '
                                                          'precise annotation rule unverified'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_SOCIAL_BOOK_READABILITY_CLEAR.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '39e7444cdb470e4681f6c9ecde7212b59813a357dadd53dc87649763bc1d6495'},
                         {'url': 'https://github.com/scrosseye/CLEAR-Corpus',
                          'evidence': 'Dataset authors provide passage metadata and multiple '
                                      'readability indices; the benchmark target is New '
                                      'Dale-Chall, not BT Easiness.'}],
             'review_notes': ['Do not conflate the chosen formula target with CLEAR human-rated BT '
                              'Easiness. British Words definition needs further source '
                              'confirmation.'],
             'target_unit': 'New Dale-Chall formula score'}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=13,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='New Dale Chall Readability Formula',
)
