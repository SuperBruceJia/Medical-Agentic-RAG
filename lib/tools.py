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

generate_options = {
    "type": "function",
    "function": {
        "name": "generate_options",
        "description": "Conduct a comprehensive analysis of the patient's specific condition and needs, generating most likely options to answer the user's query and including a differential diagnosis if applicable."
                       "Highlight key differences and relevance between each option and the case presented.",
        "parameters": {
            "type": "object",
            "properties": {
                "analysis": {
                    "type": "string",
                    "description": "A comprehensive analysis of the patient's specific condition and needs, generating most likely options to answer the user's query and detailing their relevance to the patient's case."
                }
            },
            "required": ["analysis"]
        }
    }
}

perform_comparison = {
    "type": "function",
    "function": {
        "name": "perform_comparison",
        "description": "Compare and analyze all available options based on the patient's specific condition and needs. "
                       "Highlight key differences and relevance between each option and the case presented.",
        "parameters": {
            "type": "object",
            "properties": {
                "comparisons": {
                    "type": "string",
                    "description": "A structured comparison of all options, detailing their relevance to the patient's case."
                }
            },
            "required": ["comparisons"]
        }
    }
}

enable_search = {
    "type": "function",
    "function": {
        "name": "enable_search",
        "description": "Indicate whether external evidence should be searched to support the patient's diagnosis "
                       "based on the current clinical context and the need for additional information.",
        "parameters": {
            "type": "object",
            "properties": {
                "search": {
                    "type": "string",
                    "description": "Answer 'yes' or 'no' to indicate search necessity."
                }
            },
            "required": ["search"]
        }
    }
}

relevance_analysis = {
    "type": "function",
    "function": {
        "name": "relevance_analysis",
        "description": "Assess the relevance of each document in relation to the patient's presentation "
                       "and provide a detailed analysis.",
        "parameters": {
            "type": "object",
            "properties": {
                "analysis": {
                    "type": "string",
                    "description": "A comprehensive analysis detailing the relevance of "
                                   "each document to the patient's presentation, "
                                   "highlighting key matches, inconsistencies, and important findings."
                }
            },
            "required": ["analysis"]
        }
    }
}

locate_evidence = {
    "type": "function",
    "function": {
        "name": "locate_evidence",
        "description":
            "Retrieve relevant evidence from the relevance analysis based on the patient's presentation. "
            "If multiple pieces of relevant evidence are found, return them as a list. "
            "Each piece of relevant information must be followed by the specific article's ID enclosed in <quote></quote> tags. "
            "If no relevant evidence is found, simply return 'evidence': 'No relevant evidence found for the patient's diagnosis.'",
        "parameters": {
            "type": "object",
            "properties": {
                "evidence": {
                    "type": "string",
                    "description": "Relevant evidence applicable to the patient's presentation, "
                                   "with article IDs in <quote></quote> tags."
                }
            },
            "required": ["evidence"]
        }
    }
}
