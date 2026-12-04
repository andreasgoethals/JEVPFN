"""US Accidents (MUL_TEXT_US_ACCIDENTS): US road-accident traffic impact."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'MUL_TEXT_US_ACCIDENTS',
                 'name': 'US Accidents',
                 'slug': 'multabench-us-accidents',
                 'version': 1,
                 'paper_summary': {'rows': 100001, 'text_columns': 6, 'non_text_columns': 38},
                 'text_columns': ['Description',
                                  'Street',
                                  'City',
                                  'County',
                                  'Zipcode',
                                  'Airport_Code'],
                 'sha256': {'data.csv': '0ea60d271a283ce9c6552f6248cf43f4891b04891eb41344ec1a347dddb1ce65',
                            'metadata.json': '948dca7188c1c21927ce67f1f46b087dac84309a1483f1d8173015c81339a672'},
                 'directory': '08_us_accidents'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Severity',
             'task_type': 'multiclass_classification',
             'dataset_display_name': 'US road-accident traffic impact',
             'observation_unit': 'one reported road accident in the United States',
             'target_display_name': 'accident severity in terms of impact on traffic',
             'target_definition': 'accident severity in terms of impact on traffic',
             'text_column_definitions': {'Description': 'traffic-incident description',
                                         'Street': 'street or road name',
                                         'City': 'city',
                                         'County': 'county',
                                         'Zipcode': 'postal ZIP code',
                                         'Airport_Code': 'associated airport/weather-station code'},
             'classes': [{'value': 1,
                          'description': 'traffic-impact severity level 1, the lowest level'},
                         {'value': 2, 'description': 'traffic-impact severity level 2 of 4'},
                         {'value': 3, 'description': 'traffic-impact severity level 3 of 4'},
                         {'value': 4,
                          'description': 'traffic-impact severity level 4, the highest level'}],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/MUL_TEXT_TRANSPORTATION_US_ACCIDENTS_MARCH23.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': 'aa2f5846b47b0a6c18eb5419d909a31df8e302291e2dae96fdfd528af499096d'},
                         {'url': 'https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents',
                          'evidence': 'Publisher data dictionary describes a 1-4 traffic-impact '
                                      'scale; not an injury or fatality count.'},
                         {'url': 'https://arxiv.org/html/1906.05409',
                          'evidence': 'Dataset authors document traffic-report collection and '
                                      'severity as a traffic attribute.'}],
             'review_notes': ['Do not invent delay cutoffs or fatality meanings for levels 1-4. No '
                              'distinct verbal boundaries for levels 2 and 3 were verified.']}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=8,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='multiclass_classification',
    target='Severity',
)
