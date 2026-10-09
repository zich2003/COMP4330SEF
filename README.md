## Dataset Preparation

## Dataset Setup

### 1. CheXpert-v1.0-small Dataset
The CheXpert-v1.0-small dataset can be manually downloaded from Kaggle or the Stanford MLGroup official website.
1. Download `CheXpert-v1.0-small.zip`.
2. Unzip the file and place the folder under `./data/`.

### 2. Guangzhou Pediatric Chest X-Ray Dataset
The Guangzhou Pediatric Chest X-Ray dataset can be downloaded from Kaggle (`tolgadincer/labeled-chest-xray-images` or `paultimothymooney/chest-xray-pneumonia`).
1. Download the dataset zip file.
2. Unzip the file and ensure the extracted directory is placed under `./data/chest_xray/`.

---

### Final Directory Structure
The final folder structure under `./data/` should be formatted as follows:

```text
└── data/
    ├── CheXpert-v1.0-small/
    │   ├── train/
    │   ├── valid/
    │   ├── train.csv
    │   └── valid.csv
    └── chest_xray/
        ├── train/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        ├── test/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── val/
            ├── NORMAL/
            └── PNEUMONIA/