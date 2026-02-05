# Dataset

## Access and Sharing
The dataset used in the thesis is not publicly shared because it is intended for separate publication and contains restricted material. This repository does not include the original images, masks, or label files.

To make the project understandable, this document describes the dataset structure and how it is used in the pipeline.

## Task Definition
- **Input:** Lateral cephalometric X-ray
- **Output 1 (Segmentation):** Binary mask for cervical vertebrae region (used to extract vertebra-focused patches)
- **Output 2 (Classification):** CVM stage label from **CS1 to CS6**

## Label Format
Each image is associated with a single CVM stage label:
- CS1, CS2, CS3, CS4, CS5, CS6
In the working code, labels were stored as integers 1–6 and converted to 0–5 when needed for training.

## Data Organization
In the original thesis work, the dataset was organized under a single root folder. The structure was as follows:

lcr_data/
- Images/           (X-ray images; common formats included .jpg and .bmp)
- Masks/            (segmentation masks; commonly .tif)
- Mask_Data/        (inferenced outputs from the segmentation stage)
- Test/             (a held-out subset used during experiments)
- labels_images.csv
- labels_maskdata.csv
- labels_test.csv

## Class Imbalance
The dataset used during the thesis was imbalanced, with **CS3 and CS4** having substantially more samples than other stages. This imbalance impacted classification performance and interpretation of accuracy metrics.

## Notes on Ethics and Privacy
Medical imaging data requires careful handling. This repository intentionally excludes raw data and focuses on describing the technical workflow and lessons learned.
