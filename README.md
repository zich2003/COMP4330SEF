# Cross-Domain Pneumonia Classification

COMP4330SEF research project on transferring chest X-ray classifiers from adult CheXpert to the Guangzhou pediatric dataset. The project compares ConvNeXt-Tiny, ResNet-18, and DenseNet-121 and includes supervised baselines, a frozen-feature domain probe, test-time adaptation methods, and domain-adversarial training.

## Install dependencies

Run the commands from the project root. Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, `source .venv/Scripts/activate` in Git Bash on Windows, or `.venv\Scripts\Activate.ps1` in PowerShell.

On Windows or Linux, install the matching PyTorch and torchvision builds before installing the remaining packages. For CPU only:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For a compatible NVIDIA setup, use the [official PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/#v2110) for the same version pair. On macOS, install directly from `requirements.txt`. Model constructors may download ImageNet weights on first use.

## Prepare the datasets

Download [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) and the [Guangzhou pediatric chest X-rays](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) separately. Use the pediatric archive layout and filename convention expected by the project splitter. The archive must have `train` and `test` directories containing `NORMAL` and `PNEUMONIA`. The splitter reads the patient ID from the second hyphen-separated field of each filename.

```text
data/
├── CheXpert-v1.0-small/
│   ├── train/
│   ├── valid/
│   ├── train.csv
│   └── valid.csv
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

Training and evaluation expect `data_split.csv` in both dataset roots. Reuse the original split manifests when reproducing the archived experiments. To generate fresh manifests on the layout above, run:

```bash
python -c "import sys,yaml; sys.path.insert(0,'src'); from datasets import split_dataset; cfg=yaml.safe_load(open('configs/dataset_cfg.yaml')); [split_dataset(cfg[key]) for key in ('chexpert','chest_xray')]"
```

This command writes or replaces both split CSVs. The splitters group images by patient ID and allocate approximately 80%/10%/10% of patients to train, validation, and test with seed 42. The current loaders use CheXpert's shared `data_split.csv` for both multi-label and pneumonia-only runs and filter rows by the requested labels. The optional `scripts/download.sh` uses the separate Kaggle CLI and requires Kaggle access.

## Train and adapt

These commands use the option names defined by the current CLI, including `--critersion` and the trainer key `adversial`.

| Experiment | Dataset | Trainer | Checkpoint selection or adaptation data |
| --- | --- | --- | --- |
| Adult source-only pneumonia | `chexpert_pneumonia` | `oracle` | Adult validation ROC-AUC |
| Pediatric supervised reference | `chest_xray` | `oracle` | Pediatric validation ROC-AUC |
| Adult multi-label baseline | `chexpert` | `oracle` | Validation ROC-AUC, 13 outputs in the configured task order |
| AdaBN, TENT, EATA | `adv` | `bn`, `tent`, `eata` | Adapt from a source checkpoint using the target training split |
| DANN | `adv` | `adversial` | Source task labels during training and labeled target validation AP for early stopping |

For example, train a pediatric DenseNet-121 baseline:

```bash
python src/main.py --dataset chest_xray --model densenet --critersion MaskedBCEWithLogitsLoss --trainer oracle --epochs 5 --expt tgt_only --pos-weights 0.34
```

To run DANN with an existing adult DenseNet pneumonia checkpoint:

```bash
python src/main.py --dataset adv --model densenet --critersion MaskedBCEWithLogitsLoss --trainer adversial --epochs 15 --expt dann --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_sur_only.pth
```

Use a checkpoint that matches the selected backbone and output head. The constructors initialize from ImageNet weights even when `--pretrained_path` is omitted. The AdaBN, TENT, and EATA implementations use BatchNorm, so use `resnet` or `densenet` for these runs. EATA also uses source data to estimate its Fisher penalty. Check the printed save path before evaluating a new run.

## Evaluate and reproduce figures

Evaluate a source checkpoint on the pediatric test split:

```bash
python src/eval.py --dataset chest_xray --model DenseNet --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_sur_only.pth --experiment_name source_only_target_recheck
```

Confirm the output reports that the intended checkpoint loaded. The command saves probabilities and labels as `checkpoints/DenseNet/analyze/source_only_target_recheck.csv`. The current evaluation script prints a classification report at a threshold of 0.30. To reproduce the report's operating-point comparisons, recompute recall and false-positive rate at 0.50 from the exported probabilities. ROC-AUC and average precision are computed from the continuous scores.

- `configs/` contains the dataset, model, loss, optimizer, and trainer settings.
- `checkpoints/<model>/weights/` contains archived weights where available. `checkpoints/<model>/analyze/` contains baseline, domain probe, and adaptation evaluation CSVs.
- `analyze/boundary_analysis.py` plots the recall–threshold curves for the configured CSVs. `analyze/eval_source_pathologies.py` evaluates adult pathology heads where the required checkpoints are available.
- `scripts/` contains experiment wrappers. Review their checkpoint paths and model names before running them.

This project is an experimental benchmark. The results describe the supplied datasets and checkpoint exports.
