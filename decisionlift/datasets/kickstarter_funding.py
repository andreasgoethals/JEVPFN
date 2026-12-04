"""Kickstarter (BIN_TEXT_KICKSTARTER_FUNDING): Kickstarter project funding."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'BIN_TEXT_KICKSTARTER_FUNDING',
                 'name': 'Kickstarter',
                 'slug': 'multabench-kickstarter-funding',
                 'version': 1,
                 'paper_summary': {'rows': 86502, 'text_columns': 3, 'non_text_columns': 6},
                 'text_columns': ['name', 'desc', 'keywords'],
                 'sha256': {'data.csv': '29fc9013b44778fc280905ab1e07b4f7d1e42b62333c7af5a5e704a9a17d2371',
                            'metadata.json': 'd4443dab3681016ab6d7a3d4c1b2a560aba9410016d7d8205bc56429a1b8f711'},
                 'directory': '03_kickstarter_funding'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Funding Status',
             'task_type': 'binary_classification',
             'dataset_display_name': 'Kickstarter project funding',
             'observation_unit': 'one Kickstarter project',
             'target_display_name': 'project funding outcome',
             'target_definition': 'whether the project achieved its funding goal',
             'text_column_definitions': {'name': 'project title',
                                         'desc': 'project description',
                                         'keywords': 'project keywords'},
             'classes': [{'value': 'Failed', 'description': 'funding goal not achieved'},
                         {'value': 'Successful', 'description': 'funding goal achieved'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/BIN_TEXT_PROFESSIONAL_KICKSTARTER_FUNDING.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '55d5acc8af8965f6a98e1ede508157f8957461756fcdec13281cda37541fad28'}],
             'review_notes': []}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=3,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='binary_classification',
    target='Funding Status',
)
