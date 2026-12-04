"""Jigsaw Toxicity (BIN_TEXT_JIGSAW_TOXICITY): Jigsaw online comment toxicity."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'BIN_TEXT_JIGSAW_TOXICITY',
                 'name': 'Jigsaw Toxicity',
                 'slug': 'multabench-jigsaw-toxicity',
                 'version': 1,
                 'paper_summary': {'rows': 100000, 'text_columns': 1, 'non_text_columns': 30},
                 'text_columns': ['comment_text'],
                 'sha256': {'data.csv': 'f7fc03fae6417d9d672b20ac2a5da5d9b3cb9d9e9f4b174610bc32379b6d9d38',
                            'metadata.json': '982ef528956e01422c3e7a943422202c39579f673c01ba302a7171cfb8dc66af'},
                 'directory': '02_jigsaw_toxicity'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Is Toxic',
             'task_type': 'binary_classification',
             'dataset_display_name': 'Jigsaw online comment toxicity',
             'observation_unit': 'one online comment',
             'target_display_name': 'comment toxicity',
             'target_definition': 'whether the comment is toxic',
             'text_column_definitions': {'comment_text': 'comment text'},
             'classes': [{'value': False, 'description': 'non-toxic comment'},
                         {'value': True, 'description': 'toxic comment'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/BIN_TEXT_SOCIAL_JIGSAW_TOXICITY.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': 'ff9c3d2a6e91b0b181933199c230b68304c0d86fc719602aeb9e330a4bfe7e46'},
                         {'url': 'https://github.com/sxjscience/automl_multimodal_benchmark/blob/77edc53ef7e8a91ea4cfdaa336b353af66e3db00/multimodal_text_benchmark/scripts/data_processing/process_jigsaw.py',
                          'evidence': 'The benchmark preparation defines target as the original '
                                      'toxicity annotation > 0.5. MulTaBench renames it Is '
                                      'Toxic.'}],
             'review_notes': []}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=2,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='binary_classification',
    target='Is Toxic',
)
