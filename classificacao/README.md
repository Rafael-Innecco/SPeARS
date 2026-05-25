# Classificação

Fine-tunes a ResNet-50 to classify pedestrians as over or under 60 years old, using the [PA-100K](https://huggingface.co/datasets/tuandunghcmut/PA-100K) dataset.

## Setup

Fetch the dataset (requires ~3 GB):

```bash
bash pa100k/setup.sh
```

Install dependencies from the repo root:

```bash
pip install -r requirements.txt
```

## Training

All scripts run from this directory (`classificacao/`).

```bash
python train.py                          # default settings
python train.py --epochs 20 --lr 5e-4    # custom run
python train.py --sanity                 # smoke test: overfits on 1% of train data
```

Checkpoints are saved to `checkpoints/model.pt` by default. Run `python train.py --help` for all options.

**On Colab:** open `train.ipynb`, switch the runtime to GPU, and run the cells top to bottom. The setup cell clones the repo and fetches the dataset automatically.

## Evaluation

```bash
python eval.py --checkpoint checkpoints/model.pt            # test split (default)
python eval.py --checkpoint checkpoints/model.pt --split val
```

Reports loss, accuracy, precision, recall, and F1 for the over-60 class.

## Hyperparameter search

```bash
python hpo.py --max-evals 20
```

Results are saved to `hyperopt_trials.p` and resumed automatically on subsequent runs.
