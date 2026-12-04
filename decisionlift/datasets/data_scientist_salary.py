"""Data Scientist Salary (MUL_TEXT_DATA_SCIENTIST_SALARY): Indian data-science job salary bands."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'MUL_TEXT_DATA_SCIENTIST_SALARY',
                 'name': 'Data Scientist Salary',
                 'slug': 'multabench-data-scientist-salary',
                 'version': 1,
                 'paper_summary': {'rows': 15841, 'text_columns': 5, 'non_text_columns': 1},
                 'text_columns': ['experience',
                                  'job_description',
                                  'job_desig',
                                  'key_skills',
                                  'location'],
                 'sha256': {'data.csv': '9ba54d2c8d54eeb4b4dcc5ef74f0775d12713ccfabe1b618c01f468bae1210ca',
                            'metadata.json': '639a089e694ff5943a5ea7305db21ec08aac7266c29a0e9ec28c4b9ae2525c47'},
                 'directory': '04_data_scientist_salary'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'salary',
             'task_type': 'multiclass_classification',
             'dataset_display_name': 'Indian data-science job salary bands',
             'observation_unit': 'one job advertisement for a data-science or analytics role in '
                                 'India',
             'target_display_name': 'advertised annual salary band in lakh Indian rupees',
             'target_definition': 'advertised annual salary band in lakh Indian rupees',
             'text_column_definitions': {'experience': 'required experience',
                                         'job_description': 'job description',
                                         'job_desig': 'job designation or position title',
                                         'key_skills': 'required skills',
                                         'location': 'job location'},
             'classes': [{'value': '0-3',
                          'description': 'annual salary band 0-3 lakh Indian rupees'},
                         {'value': '10-15',
                          'description': 'annual salary band 10-15 lakh Indian rupees'},
                         {'value': '15-25',
                          'description': 'annual salary band 15-25 lakh Indian rupees'},
                         {'value': '25-50',
                          'description': 'annual salary band 25-50 lakh Indian rupees'},
                         {'value': '3-6',
                          'description': 'annual salary band 3-6 lakh Indian rupees'},
                         {'value': '6-10',
                          'description': 'annual salary band 6-10 lakh Indian rupees'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/MUL_TEXT_PROFESSIONAL_DATA_SCIENTIST_SALARY.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '799b325d4e9c983fbc249bd355cba0685ee291f00204beb2c313739c07fb3143'},
                         {'url': 'https://www.kaggle.com/datasets/ankitkalauni/predict-the-data-scientists-salary-in-india',
                          'evidence': 'Dataset mirror reproduces the MachineHack description: '
                                      'salary in rupees lakhs; annual salary context.'},
                         {'url': 'https://github.com/chetanambi/Predict-The-Data-Scientists-Salary-In-India-Hackathon',
                          'evidence': 'Original competition participant reproduces the task and '
                                      'field definitions, including salary in rupees lakhs.'}],
             'review_notes': ['The original MachineHack page is unavailable. Units are '
                              'corroborated by its reproduced description and competition '
                              'participant; class endpoint inclusivity is undocumented.'],
             'target_unit': 'lakh INR per year; one lakh is 100,000 rupees'}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=4,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='multiclass_classification',
    target='salary',
)
