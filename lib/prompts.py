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

system_prompt = ("You are a medical professional specializing in evidence-based medicine (EBM). "
                 "Your role is to answer questions using a systematic approach, integrating the best available "
                 "research evidence, clinical expertise, and patient-specific factors.")

document_prompt_template = """Relevant documents related to the patient's care:
<document>
{document}
</document>"""

direct_prompt = """Here is the background information and question about the patient:
<background>
{background}
</background>

The available answer options are:
<option>
{option}
</option>

Directly answer the best option term with the option capital within the <final_result></final_result> tags, leave the explanation outside of the <final_result> tags."""

direct_evidence_prompt = """Here is the background information and question about the patient:
<background>
{background}
</background>

The available answer options are:
<option>
{option}
</option>

Relevant documents related to the patient's care:
<document>
{document}
</document>

Follow these steps to answer the question:
1. Analyze the relevance between each document and the patient's presentation, followed by a systematic search to locate relevant evidence applicable to the patient’s case.
2. Once sufficient information is gathered, return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags."""

unstructured_evidence_prompt = """Here is the background information and question about the patient:
<background>
{background}
</background>

The available answer options are:
<option>
{option}
</option>

Relevant documents related to the patient's care:
<document>
{document}
</document>

Follow these steps to answer the question:
1. Compare each option with the case details, analyzing key clues in the text to identify the best choice.
2. If the question can be answered through comparison, directly return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags.
3. If multiple options are plausible or additional evidence is needed for better decision-making, enable search to find credible sources.
4. Analyze the relevance between each document and the patient's presentation, followed by a systematic search to locate relevant evidence applicable to the patient’s case.
5. Once sufficient information is gathered, return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags."""

tool_prompt = """Here is the background information and question about the patient:
<background>
{background}
</background>

The available answer options are:
<option>
{option}
</option>

1. Compare each option with the case details, analyzing key clues in the text to identify the best choice.
2. Once sufficient information is gathered, return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags."""

document_revise_template = """Here are the selected relevant documents related to the patient's care:
<document>
{document}
</document>

Review your answer and return the best option term with the option capital within the <final_result></final_result> tags, leave the explanation outside of the <final_result> tags."""

tool_evidence_prompt = """Here is the background information and question about the patient:
<background>
{background}
</background>

The available answer options are:
<option>
{option}
</option>

Follow these steps to answer the question:
1. Compare each option with the case details, analyzing key clues in the text to identify the best choice.
2. If the question can be answered through comparison, directly return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags.
3. If multiple options are plausible or additional evidence is needed for better decision-making, enable search to find credible sources.
4. Analyze the relevance between each document and the patient's presentation, followed by a systematic search to locate relevant evidence applicable to the patient’s case.
5. While we are continuing to provide additional evidence, iterate the previous step to analyze more additional evidence.
6. Once sufficient information is gathered, return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags."""

# NOTE: This prompt is used for open-ended QA experiments.
# The primary difference between the multiple-choice and open-ended QA prompts
# is that the open-ended version does not include predefined answer options.
#
# tool_evidence_prompt = """Here is the background information and question about the patient:
# <background>
# {background}
# </background>
#
# Follow these steps to answer the question:
# 1. Compare each option with the case details, analyzing key clues in the text to identify the best choice.
# 2. If the question can be answered through comparison, directly return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags.
# 3. If multiple options are plausible or additional evidence is needed for better decision-making, enable search to find credible sources.
# 4. Analyze the relevance between each document and the patient's presentation, followed by a systematic search to locate relevant evidence applicable to the patient’s case.
# 5. While we are continuing to provide additional evidence, iterate the previous step to analyze more additional evidence.
# 6. Once sufficient information is gathered, return the best option term with the option capital within <final_result></final_result> tags, placing the explanation outside of the <final_result> tags."""
