"""Video Games Sales (REG_TEXT_VIDEO_GAMES_SALES): Worldwide video-game sales."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_VIDEO_GAMES_SALES',
                 'name': 'Video Games Sales',
                 'slug': 'multabench-video-games-sales',
                 'version': 1,
                 'paper_summary': {'rows': 16598, 'text_columns': 2, 'non_text_columns': 3},
                 'text_columns': ['Name', 'Publisher'],
                 'sha256': {'data.csv': '635a4b91782c5d0f2f809614bfa86c66687b2ea781c90f8d6397e815a5e73d8d',
                            'metadata.json': 'f364bad35542e994be2731225edb21c45233d37c800d132775f8ca41dc40f744'},
                 'directory': '19_video_games_sales'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Global_Sales',
             'task_type': 'regression',
             'dataset_display_name': 'Worldwide video-game sales',
             'observation_unit': 'one video-game release record',
             'target_display_name': 'worldwide video-game sales in millions of copies',
             'target_definition': 'worldwide video-game sales in millions of copies',
             'text_column_definitions': {'Name': 'video-game title',
                                         'Publisher': 'video-game publisher'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_SOCIAL_VIDEO_GAMES_SALES.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '6553a3caed945c3318d45e53db12aa1e00e5f0f39edb27cd2b6bed60be436c97'},
                         {'url': 'https://www.kaggle.com/datasets/gregorut/videogamesales',
                          'evidence': 'Dataset publisher documents worldwide/regional sales and '
                                      'original VGChartz scrape.'}],
             'review_notes': [],
             'target_unit': 'millions of copies'}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=19,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='Global_Sales',
)
