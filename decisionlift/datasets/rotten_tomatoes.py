"""Rotten Tomatoes (REG_TEXT_ROTTEN_TOMATOES): Movie ratings in the Rotten Tomatoes-named source file."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_ROTTEN_TOMATOES',
                 'name': 'Rotten Tomatoes',
                 'slug': 'multabench-rotten-tomatoes',
                 'version': 1,
                 'paper_summary': {'rows': 7158, 'text_columns': 13, 'non_text_columns': 2},
                 'text_columns': ['Name',
                                  'Release Date',
                                  'Director',
                                  'Creator',
                                  'Actors',
                                  'Cast',
                                  'Language',
                                  'Country',
                                  'RatingCount',
                                  'ReviewCount',
                                  'Genre',
                                  'Filming Locations',
                                  'Description'],
                 'sha256': {'data.csv': 'ebbddedd9beea465563ea26250bfbce951e371b4972f938394a67c4d4d8196c6',
                            'metadata.json': '8d492af42684543b85e5bd8187f371dbddddadaae3b50806266df2da529bd9a6'},
                 'directory': '16_rotten_tomatoes'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'RatingValue',
             'task_type': 'regression',
             'dataset_display_name': 'Movie ratings in the Rotten Tomatoes-named source file',
             'observation_unit': 'one movie record',
             'target_display_name': 'recorded movie rating value',
             'target_definition': 'recorded movie rating value',
             'text_column_definitions': {'Name': 'movie title',
                                         'Release Date': 'release-date text',
                                         'Director': 'director names',
                                         'Creator': 'creator credits',
                                         'Actors': 'actor names',
                                         'Cast': 'cast names',
                                         'Language': 'movie languages',
                                         'Country': 'countries',
                                         'RatingCount': 'number of ratings, stored as text',
                                         'ReviewCount': 'review counts, stored as text',
                                         'Genre': 'movie genres',
                                         'Filming Locations': 'filming locations',
                                         'Description': 'movie description'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_SOCIAL_MOVIES_ROTTEN_TOMATOES.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': 'd5c19fd1dc66a632a474826a123e51eb0369581c880864da3b0ada5d0b67a0bd'}],
             'review_notes': ['The legacy source file is named rotten_tomatoes.csv but the '
                              'annotation does not establish whether RatingValue is a Tomatometer, '
                              'audience or IMDb scale. Do not call it a percentage or impose a '
                              'rating denominator.']}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=16,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='RatingValue',
)
