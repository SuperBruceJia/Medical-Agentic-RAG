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

# USMLE STEP 3 Benchmark
python diagnosis.py --benchmark USMLE_STEP_3 --mode "tool_using_open_book" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
python diagnosis.py --benchmark USMLE_STEP_3 --mode "tool_using_close_book" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
python diagnosis.py --benchmark USMLE_STEP_3 --mode "direct_prompt" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
python diagnosis.py --benchmark USMLE_STEP_3 --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
python diagnosis.py --benchmark USMLE_STEP_3 --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"

# USMLE STEP 2 Benchmark
python diagnosis.py --benchmark USMLE_STEP_2 --mode "tool_using_open_book" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
python diagnosis.py --benchmark USMLE_STEP_2 --mode "tool_using_close_book" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
python diagnosis.py --benchmark USMLE_STEP_2 --mode "direct_prompt" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
python diagnosis.py --benchmark USMLE_STEP_2 --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
python diagnosis.py --benchmark USMLE_STEP_2 --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"

# USMLE STEP 1 Benchmark
python diagnosis.py --benchmark USMLE_STEP_1 --mode "tool_using_open_book" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
python diagnosis.py --benchmark USMLE_STEP_1 --mode "tool_using_close_book" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
python diagnosis.py --benchmark USMLE_STEP_1 --mode "direct_prompt" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
python diagnosis.py --benchmark USMLE_STEP_1 --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
python diagnosis.py --benchmark USMLE_STEP_1 --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"

# PubMedQA Benchmark
python diagnosis.py --benchmark PubMedQA --mode "tool_using_open_book" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
python diagnosis.py --benchmark PubMedQA --mode "tool_using_close_book" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
python diagnosis.py --benchmark PubMedQA --mode "direct_prompt" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
python diagnosis.py --benchmark PubMedQA --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
python diagnosis.py --benchmark PubMedQA --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"

# MedExpQA Benchmark
python diagnosis.py --benchmark MedExpQA --mode "tool_using_open_book" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
python diagnosis.py --benchmark MedExpQA --mode "tool_using_close_book" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
python diagnosis.py --benchmark MedExpQA --mode "direct_prompt" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
python diagnosis.py --benchmark MedExpQA --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
python diagnosis.py --benchmark MedExpQA --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"

# MedQA Benchmark
python diagnosis.py --benchmark MedQA --mode "tool_using_open_book" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
python diagnosis.py --benchmark MedQA --mode "tool_using_close_book" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
python diagnosis.py --benchmark MedQA --mode "direct_prompt" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
python diagnosis.py --benchmark MedQA --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
python diagnosis.py --benchmark MedQA --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
