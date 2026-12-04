"""Montgomery Salaries (REG_TEXT_MONTGOMERY_SALARIES): Montgomery County employee annual salaries."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_MONTGOMERY_SALARIES',
                 'name': 'Montgomery Salaries',
                 'slug': 'multabench-montgomery-salaries',
                 'version': 1,
                 'paper_summary': {'rows': 9228, 'text_columns': 3, 'non_text_columns': 8},
                 'text_columns': ['full_name', 'division', 'employee_position_title'],
                 'sha256': {'data.csv': '0dc600a333a8dea50d50abd0d00e75ca75fc7c61bdfd8f5579ff1e871b283bf6',
                            'metadata.json': '1aed1b3817933b5151da7e3574ab2c971409d7099c32045dbcd39c0d486181ab'},
                 'directory': '15_montgomery_salaries'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'current_annual_salary',
             'task_type': 'regression',
             'dataset_display_name': 'Montgomery County employee annual salaries',
             'observation_unit': 'one employee salary record for Montgomery County, Maryland',
             'target_display_name': 'current annual employee salary',
             'target_definition': 'current annual employee salary',
             'text_column_definitions': {'full_name': 'employee full name',
                                         'division': 'organizational division',
                                         'employee_position_title': 'employee position title'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_PROFESSIONAL_EMPLOYEE_SALARY_MONTGOMERY.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '0a1f03f18ee404d3e172bf643e28672e24c104633f2d2e32ddaf5ca7dc00db33'}],
             'review_notes': []}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=15,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='current_annual_salary',
)
