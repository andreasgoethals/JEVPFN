"""Vancouver Salaries (REG_TEXT_VANCOUVER_SALARIES): City of Vancouver employee remuneration."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_VANCOUVER_SALARIES',
                 'name': 'Vancouver Salaries',
                 'slug': 'multabench-vancouver-salaries',
                 'version': 1,
                 'paper_summary': {'rows': 44574, 'text_columns': 2, 'non_text_columns': 3},
                 'text_columns': ['name', 'title'],
                 'sha256': {'data.csv': '62463bf78d9a93c9e5bbae8b9c2f087ae335aa5dbe7c6ec60fdd334ed4c73576',
                            'metadata.json': '12e800985163992519a89cb11ddb8f479a0c1622ec4bac4c22c0095da9ca6342'},
                 'directory': '18_vancouver_salaries'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'remuneration',
             'task_type': 'regression',
             'dataset_display_name': 'City of Vancouver employee remuneration',
             'observation_unit': 'one employee remuneration record for a reporting year',
             'target_display_name': 'annual employee remuneration in Canadian dollars',
             'target_definition': 'annual employee remuneration in Canadian dollars',
             'text_column_definitions': {'name': 'employee name', 'title': 'employee job title'},
             'classes': [],
             'sources': [{'url': 'https://opendata.vancouver.ca/explore/dataset/employee-remuneration-and-expenses-earning-over-75000/information/',
                          'evidence': 'City documentation: amounts in Canadian dollars; '
                                      'remuneration may include specified payouts. Expenses are a '
                                      'separate field.'}],
             'review_notes': [],
             'target_unit': 'Canadian dollars'}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=18,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='remuneration',
)
