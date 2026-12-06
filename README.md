# Cross-Domain Pneumonia Classification

COMP4330SEF research project on transferring chest X-ray classifiers from adult CheXpert to the Guangzhou pediatric dataset. The project compares ConvNeXt-Tiny, ResNet-18, and DenseNet-121 and includes supervised baselines, a frozen-feature domain probe, test-time adaptation methods, and domain-adversarial training.

## Research questions and findings

1. **Does a higher target-domain AUROC rule out domain shift?** Pediatric AP was higher for all three source-only models, and pediatric AUROC was higher for two. The frozen-feature domain probes still separated the cohorts with only one or two errors on 512 balanced images.
2. **How does test-time adaptation affect predictions?** AdaBN increased pediatric recall for both ResNet-18 and DenseNet-121. TENT produced the highest false-positive rate among the tested TTA methods for both backbones. EATA's effect depended on the backbone.
3. **Does DANN improve pediatric detection, and what does it cost?** DANN improved pediatric AUROC and recall for both backbones. On adults, AUROC fell on all 11 other findings when evaluated with the original classification heads.
4. **Can DANN and TTA complement each other?** Adding AdaBN to DANN raised ResNet-18 pediatric recall from 89.5% to 90.1%, with one additional false positive. On DenseNet-121 it lowered the false-positive rate from 10.6% to 3.5%, while recall fell from 87.0% to 63.3%. These comparisons use a threshold of 0.50.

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

The reported supervised comparisons use 224 × 224 inputs, ImageNet initialization, batch size 64, AdamW, cosine annealing, and masked binary cross-entropy. See `configs/base.yaml` for optimizer and scheduler defaults.

| Experiment | Dataset | Trainer | Checkpoint selection or adaptation data |
| --- | --- | --- | --- |
| Adult source-only pneumonia | `chexpert_pneumonia` | `oracle` | Adult validation ROC-AUC |
| Pediatric supervised reference | `chest_xray` | `oracle` | Pediatric validation ROC-AUC |
| Adult multi-label baseline | `chexpert` | `oracle` | Validation ROC-AUC, 13 outputs in the configured task order |
| AdaBN, TENT, EATA | `adv` | `bn`, `tent`, `eata` | Adapt from a source checkpoint using the target training split |
| DANN | `adv` | `adversial` | Source task labels during training and labeled target validation AP for early stopping |
| DANN + AdaBN | `adv` | `bn` | Apply AdaBN to the DANN checkpoint using the target training split |

For example, train a pediatric DenseNet-121 baseline:

```bash
python src/main.py --dataset chest_xray --model densenet --critersion MaskedBCEWithLogitsLoss --trainer oracle --epochs 5 --expt tgt_only --pos-weights 0.34
```

To run DANN with an existing adult DenseNet pneumonia checkpoint:

```bash
python src/main.py --dataset adv --model densenet --critersion MaskedBCEWithLogitsLoss --trainer adversial --epochs 15 --expt dann --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_sur_only.pth
```

Use a checkpoint that matches the selected backbone and output head. The constructors initialize from ImageNet weights when `--pretrained_path` is omitted. The reported TTA comparisons use ResNet-18 and DenseNet-121. AdaBN updates BatchNorm statistics, TENT adapts BatchNorm affine parameters, and EATA adapts normalization affine parameters with sample selection and a Fisher penalty estimated from source training data.

To apply AdaBN to a DenseNet DANN checkpoint and evaluate the adapted model:

```bash
python src/main.py --dataset adv --model densenet --critersion MaskedBCEWithLogitsLoss --trainer bn --expt DenseNet_dann_adabn --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_dann.pth
python src/eval.py --dataset chest_xray --model densenet --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_dann_adabn.pth --experiment_name DenseNet_dann_adabn_recheck
```

For standalone AdaBN, start from the adult source-only checkpoint and use distinct output names. Check the printed save path before evaluating a new run. Use `src/eval_tent.py` for TENT checkpoints so evaluation uses batch statistics.

## Evaluate and reproduce figures

Evaluate a source checkpoint on the pediatric test split:

```bash
python src/eval.py --dataset chest_xray --model DenseNet --pretrained_path ./checkpoints/DenseNet/weights/DenseNet_sur_only.pth --experiment_name source_only_target_recheck
```

Confirm the output reports that the intended checkpoint loaded. The command saves probabilities and labels as `checkpoints/DenseNet/analyze/source_only_target_recheck.csv`. The current evaluation script prints a classification report at a threshold of 0.30. To reproduce the report's operating-point comparisons, recompute recall and false-positive rate at 0.50 from the exported probabilities. ROC-AUC and average precision are computed from the continuous scores.

The report compares the following pediatric prediction exports under `checkpoints/<model>/analyze/`. Checkpoints and exports are local artifacts and may need to be regenerated after cloning.

| Experiment | ResNet-18 export | DenseNet-121 export |
| --- | --- | --- |
| Source-only on pediatric test data | `source_only_target_test.csv` | `source_only_target_test.csv` |
| DANN | `ResNet_DANN.csv` | `DenseNet_DANN.csv` |
| DANN + AdaBN | `ResNet_bn_DANN.csv` | `DenseNet_BN_DANN.csv` |
| Pediatric supervised reference | `oracle_target_test.csv` | `oracle_target_test.csv` |

- `configs/` contains the dataset, model, loss, optimizer, and trainer settings.
- `checkpoints/<model>/weights/` contains archived weights where available. `checkpoints/<model>/analyze/` contains baseline, domain probe, and adaptation evaluation CSVs.
- `analyze/boundary_analysis.py` plots recall across thresholds. Set its input paths to the exports above when reproducing the combined runs. `analyze/eval_source_pathologies.py` evaluates adult pathology heads where the required checkpoints are available.
- `scripts/` contains experiment wrappers. Review their checkpoint paths and model names before running them.

## Evaluation limits and next steps

DANN trains the pneumonia task with adult labels and uses unlabeled pediatric images for feature alignment. The reported runs select checkpoints using labeled pediatric validation AP. This makes the evaluation protocol supervised at the model-selection stage and falls short of strict UDA. The findings come from one dataset pair, and the adult retention experiment uses frozen classification heads.

The next priority is to select checkpoints without target labels and compare DANN with and without AdaBN across random seeds. Follow-up work will use Global Attribution Mapping (GAM) to investigate shortcut learning, then test Fisher-DANN, selective adversarial alignment, and contrastive representation learning (CRL) for pediatric transfer and adult retention.
