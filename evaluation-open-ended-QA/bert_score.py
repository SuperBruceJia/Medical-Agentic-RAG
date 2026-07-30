# coding=utf-8
#
# GNU Affero General Public License v3.0 License
#
# Agentic Memory-augmented Retrieval and Evidence Grounding for Medical Question-answering Tasks
# Shuyue Jia, Subhrangshu Bit, Varuna H. Jasodanand, Yi Liu, Vijaya B. Kolachalama
# International Journal of Medical Informatics
# Paper: https://www.sciencedirect.com/science/article/pii/S1386505626000791
# Supplementary Material: https://ars.els-cdn.com/content/image/1-s2.0-S1386505626000791-mmc1.pdf
# Slides: https://shuyuej.com/files/Presentation/Evidence-Retrieval-and-Grounding.pdf
# Copyright (C) 2026 Kolachalama Laboratory at Boston University
#
# If you find our work useful in your research, please consider citing it in your publications.
# We provide a BibTeX entry below.
#
# @article{Jia2026agenticsystem,
#     title = {Agentic memory-augmented retrieval and evidence grounding for medical question-answering tasks},
#     author = {Shuyue Jia and Subhrangshu Bit and Varuna H. Jasodanand and Yi Liu and Vijaya B. Kolachalama},
#     journal = {International Journal of Medical Informatics},
#     volume = {212},
#     pages = {106339},
#     year = {2026},
#     issn = {1386-5056},
#     doi = {https://doi.org/10.1016/j.ijmedinf.2026.106339},
#     url = {https://www.sciencedirect.com/science/article/pii/S1386505626000791},
# }

import os
import json

import numpy as np
from evaluate import load

# Configure paths
ground_truth_folder = 'RESULTS_USMLE_STEP_3/tool_using_open_book_TOP_32_DOCS'
ours = 'RESULTS_USMLE_STEP_3/tool_using_open_book_TOP_32_DOCS'
OpenBioLLM = ('/projectnb/vkolagrp/brucejia/medical-analysis-engine-OpenBioLLM-70B-open-ended/RESULTS_USMLE_STEP_3'
              '/direct_prompt_TOP_32_DOCS/')
UltraMedical = ('/projectnb/vkolagrp/brucejia/medical-analysis-engine-UltraMedical-70B-open-ended/RESULTS_USMLE_STEP_3'
                '/direct_prompt_TOP_32_DOCS/')
PodGPT = ('/projectnb/vkolagrp/brucejia/medical-analysis-engine-PodGPT-70B-open-ended/RESULTS_USMLE_STEP_3'
          '/direct_prompt_TOP_32_DOCS/')

folders = [ours, OpenBioLLM, UltraMedical, PodGPT]
bertscore = load("bertscore")

for folder in folders:
    scores = []
    for filename in os.listdir(ground_truth_folder):
        if filename.endswith('.json'):
            # Load ground truth
            gt_path = os.path.join(ground_truth_folder, filename)
            with open(gt_path, 'r', encoding='utf-8') as f_gt:
                data_gt = json.load(f_gt)

            # Load corresponding prediction
            pred_path = os.path.join(folder, filename)
            with open(pred_path, 'r', encoding='utf-8') as f_pred:
                data_pred = json.load(f_pred)

            # print(f"File: {filename}")
            # print("ground_truth:", data_gt.get("ground_truth"))
            # print("prediction:", data_pred.get("prediction"))

            # Calculate BERTScore
            score = bertscore.compute(
                predictions=[data_pred.get("prediction")],
                references=[data_gt.get("ground_truth")],
                model_type="microsoft/deberta-xlarge-mnli",
                lang="en"
            )
            scores.append(score['f1'][0])
            # print("-" * 40)

    print(folder, "\n--> The average BERT Score: ", np.mean(scores))
