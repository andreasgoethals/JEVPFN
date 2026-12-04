"""Fake Job Postings (BIN_TEXT_FAKE_JOB_POSTING): Employment Scam Aegean job advertisements."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'BIN_TEXT_FAKE_JOB_POSTING',
                 'name': 'Fake Job Postings',
                 'slug': 'multabench-fake-job-posting',
                 'version': 1,
                 'paper_summary': {'rows': 12725, 'text_columns': 3, 'non_text_columns': 2},
                 'text_columns': ['title', 'salary_range', 'description'],
                 'sha256': {'data.csv': 'b6568e415ad49cb7bd23848dfbb8d381f9de590e133a5075abbf4c1a7c7c1711',
                            'metadata.json': '4543d454ae6faf856d33137278ad58553663d193a34a35740de969f9c4e652d8'},
                 'directory': '01_fake_job_posting'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'fraudulent',
             'task_type': 'binary_classification',
             'dataset_display_name': 'Employment Scam Aegean job advertisements',
             'observation_unit': 'one online job advertisement',
             'target_display_name': 'job-advertisement authenticity',
             'target_definition': 'whether the job advertisement is fraudulent',
             'text_column_definitions': {'title': 'advertised job title',
                                         'salary_range': 'advertised salary range, as written',
                                         'description': 'job advertisement description'},
             'classes': [{'value': 0, 'description': 'legitimate job advertisement'},
                         {'value': 1, 'description': 'fraudulent job advertisement'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/BIN_TEXT_PROFESSIONAL_FAKE_JOB_POSTING.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': 'd626ea93acc82c50b8b8ceb15125ee768ed39310f0c97a16a076366f0daf0016'},
                         {'url': 'https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction',
                          'evidence': 'Original dataset card: fake versus legitimate job '
                                      'advertisements; fraudulent is the binary indicator.'}],
             'review_notes': []}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=1,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='binary_classification',
    target='fraudulent',
)
