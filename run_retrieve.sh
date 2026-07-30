#!/bin/sh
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

python retrieve.py --benchmark USMLE_STEP_1 --save_folder "RETRIEVED_USMLE_STEP_1"
python retrieve.py --benchmark USMLE_STEP_2 --save_folder "RETRIEVED_USMLE_STEP_2"
python retrieve.py --benchmark USMLE_STEP_3 --save_folder "RETRIEVED_USMLE_STEP_3"
python retrieve.py --benchmark MedQA --save_folder "RETRIEVED_MedQA"
python retrieve.py --benchmark MedExpQA --save_folder "RETRIEVED_MedExpQA"
python retrieve.py --benchmark PubMedQA --save_folder "RETRIEVED_PubMedQA"
