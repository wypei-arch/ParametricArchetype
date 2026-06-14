# Parametric Archetype Model

This folder is an export of the project code with the private CSV/XLSX database excluded.

The model was trained on Singapore building databases, but the code now accepts any user database as long as the user provides the feature and target column names.

## What the model does

The main model is a learned, weighted nearest-archetype regressor:

1. Each building is represented by a feature vector.
2. A trainable weight vector learns which features matter most.
3. Weighted squared Euclidean distance is computed between each building and a small set of archetypes.
4. Distances are converted to similarity scores.
5. The prediction is formed from the selected archetype target values.

The notebooks also explore variants of the selection rule:

- `all`: soft aggregation over all archetypes.
- `closest`: hard nearest-archetype selection.
- `topk`: keep the top-$k$ most similar archetypes.
- `radius`: keep archetypes above a similarity threshold.

## Supporting experiments

- K-Means clustering on normalized building features.
- PCA visualization of the cluster structure.
- Iterative expansion of archetypes using the most informative training samples.
- Weight visualization across iterations.

## Portability

The model can be adapted to other countries, but only after preprocessing the local building data into the same feature structure and retraining the archetypes and weights.

## Folder contents

- `src/model.py`: the core distance-based model.
- `src/train.py`: reusable training script with command-line arguments.
- `src/train_incremental.py`: incremental training to evaluate performance across different data sizes.
- `src/cluster_sampling.py`: reusable archetype selection workflow.
- `src/data_utils.py`: shared loading and preprocessing helpers.
- `data/README.md`: place your private CSV/XLSX files here locally.

## Private files excluded

The following are intentionally not included in this export:

- raw CSV datasets
- Excel database files
- generated result CSVs

## Typical setup

```bash
pip install -r requirements.txt
python -m src.cluster_sampling --data your_data.csv --feature-columns col1,col2,col3 --target-column target
python -m src.train --data your_data.csv --feature-columns col1,col2,col3 --target-column target
```

The feature columns can include a mix of numeric and categorical fields. Categorical fields are one-hot encoded during preprocessing.

## Step-by-step guide

1. Put your own CSV database somewhere local on your machine.
2. Choose the feature columns and the target column in that file.
3. Run `src.cluster_sampling` first if you want to prepare archetypes from your database.
4. Run `src.train` to train the Parametric Archetype Model on the same database.
5. Check the generated files in `results/` for the selected archetypes, weights, and run summary.
6. If you are using another country's database, make sure the columns are preprocessed into the same type of feature structure before training.

Example:

```bash
python -m src.cluster_sampling --data my_buildings.csv --feature-columns construction_year,height,Type_code,k,footprint_area --target-column CUI
python -m src.train --data my_buildings.csv --feature-columns construction_year,height,Type_code,k,footprint_area --target-column CUI
```

### Incremental Training (optional)

If you want to evaluate how the model's performance changes as you increase the amount of training data, use the incremental training script:

```bash
python -m src.train_incremental --data my_buildings.csv --feature-columns construction_year,height,Type_code,k,footprint_area --target-column CUI --train-size-step 5
```

This will train the model multiple times, starting with 5 samples and incrementing by 5 each time until all available training data is used. It outputs a summary CSV showing the best MSE and L1 loss for each training size.
