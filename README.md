\# Project Overview



\## Title

\*\*Predicting Human Growth from Cervical Vertebrae Maturation (CVM) Analysis using Deep Learning\*\*



\## Context and Motivation

Cervical Vertebrae Maturation (CVM) staging is a clinically used indicator of skeletal growth. It is commonly assessed from lateral cephalometric X-rays by observing the morphology of cervical vertebrae. Automating this process could support clinical workflows by reducing manual effort and improving consistency.



Most prior work that I reviewed focuses on \*\*classification\*\* of CVM stages using cropped regions of interest (ROI). In this thesis, I explored a pipeline that explicitly models the vertebral region using \*\*segmentation\*\*, and then uses the segmented anatomy to guide \*\*patch extraction\*\* for downstream stage classification.



\## Problem Statement

Given a lateral cephalometric X-ray and an associated CVM stage label (CS1–CS6), the goal is to predict the CVM stage automatically.



\## Scope Decisions

\- The pipeline focuses on \*\*C3 and C4 vertebrae\*\*. C1–C2 were frequently overlapping with other anatomical structures, and vertebrae below C4 were often absent or partially visible in many images. C3 and C4 were the most consistently visible vertebrae across samples.

\- The work is structured as two stages:

&nbsp; 1. \*\*Segmentation of cervical vertebrae\*\* (to identify vertebral boundaries)

&nbsp; 2. \*\*Classification of CVM stage\*\* using extracted patches



\## What This Repository Contains

\- A description of the dataset structure

\- A description of the methodology and experimental setup

\- Qualitative segmentation results (example panels)

\- Quantitative results: training curves for segmentation, and confusion matrices / classification reports for classification models

\- Minimal code structure that reflects the pipeline



\## Key Outcomes (High Level)

\- The segmentation model achieved strong overlap metrics (Dice/IoU) on the held-out split used during training.

\- Classification performance was limited, and results were affected by class imbalance (CS3 and CS4 dominating) and inconsistencies across experiments/splits during the thesis period.



\## Author and Timeline

\- Author: Govindram Neware

\- Degree: Master’s thesis, Indian Institute of Science Education and Research Thiruvananthapuram (IISERTVM), May 2025



