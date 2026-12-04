"""Book Price (REG_TEXT_BOOK_PRICE): Book sale prices on the benchmark log scale."""

from decisionlift.datasets.multabench import MULTABENCH, MulTaBenchDataset

#: The pinned catalogue entry (formerly config/general/1_data_and_questions/datasets.yaml).
CATALOG_ENTRY = {'id': 'REG_TEXT_BOOK_PRICE',
                 'name': 'Book Price',
                 'slug': 'multabench-book-price',
                 'version': 1,
                 'paper_summary': {'rows': 4989, 'text_columns': 5, 'non_text_columns': 3},
                 'text_columns': ['Title', 'Author', 'Edition', 'Synopsis', 'Genre'],
                 'sha256': {'data.csv': '306d668de6068df6a89662a18dd1c4a421ce3f6a6ced57b622c5bdef264d1409',
                            'metadata.json': '488b36e92fbd6ed64c667e466a5db3b3d12a041b5efec8e7ba7f4a512fcfc1b4'},
                 'directory': '12_book_price'}

#: Source-backed meanings (formerly dataset_semantics.yaml); None outside the default suite.
SEMANTICS = {'raw_target': 'Price in USD',
             'task_type': 'regression',
             'dataset_display_name': 'Book sale prices on the benchmark log scale',
             'observation_unit': 'one book listing',
             'target_display_name': 'log-transformed book sale price',
             'target_definition': 'log-transformed book sale price',
             'text_column_definitions': {'Title': 'book title',
                                         'Author': 'book author',
                                         'Edition': 'book edition information',
                                         'Synopsis': 'book synopsis',
                                         'Genre': 'book genre'},
             'classes': [],
             'sources': [{'url': 'https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/REG_TEXT_CONSUMER_BOOK_PRICE_PREDICTION.py',
                          'evidence': 'Pinned MulTaBench dataset annotation: task, raw fields and '
                                      'source lineage.',
                          'sha256': '2f049c3366d663db0757ea78cf968842df6fca51b3d5f8e20a9c99b49a03e20e'},
                         {'url': 'https://github.com/sxjscience/automl_multimodal_benchmark/blob/77edc53ef7e8a91ea4cfdaa336b353af66e3db00/multimodal_text_benchmark/src/auto_mm_bench/datasets.py',
                          'evidence': 'BookPricePrediction.postprocess_label documents '
                                      'log10(original Price + 1). MulTaBench annotation only '
                                      'renames Price to Price in USD.'}],
             'review_notes': ['Raw column name Price in USD is misleading: upstream code describes '
                              'log10(Price + 1), not a verified currency conversion. Preserve CSV '
                              'values and use log-price wording; do not claim these numbers are '
                              'USD.'],
             'target_unit': 'log10(original price + 1); original currency not asserted'}

DATASET = MulTaBenchDataset.create(
    collection=MULTABENCH,
    order=12,
    catalog_entry=CATALOG_ENTRY,
    semantics=SEMANTICS,
    task_type='regression',
    target='Price in USD',
)
