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

import os
import json

# List of target function names
target_names_1 = {
    "perform_comparison": 0,
    "enable_search": 0
}

target_names_2 = {
    "relevance_analysis": 0,
    "locate_evidence": 0
}

# Track number of files processed
file_count_1 = 0
file_count_2 = 0


def has_enable_search_yes(resp):
    """Return True if and only if enable_search tool_call exists and search is yes."""
    if isinstance(resp, dict):
        if "tool_calls" in resp:
            for tool in resp["tool_calls"]:
                if tool.get("function", {}).get("name") == "enable_search":
                    args = tool.get("function", {}).get("arguments", "{}")
                    try:
                        args_dict = json.loads(args)
                        if args_dict.get("search", "").lower() == "yes":
                            return True
                    except Exception:
                        pass
        for v in resp.values():
            if has_enable_search_yes(v):
                return True
    elif isinstance(resp, list):
        for item in resp:
            if has_enable_search_yes(item):
                return True
    return False


def count_function_names_in_response(response, target_names):
    if isinstance(response, dict):
        # Check if it's a tool_call with a function name
        if "tool_calls" in response and isinstance(response["tool_calls"], list):
            for tool_call in response["tool_calls"]:
                func = tool_call.get("function", {})
                name = func.get("name")
                if name in target_names:
                    target_names[name] += 1

        # Recursively search all dict values
        for value in response.values():
            count_function_names_in_response(value, target_names)
    elif isinstance(response, list):
        for item in response:
            count_function_names_in_response(item, target_names)


def process_folder(folder_path):
    global file_count_1
    global file_count_2
    for filename in os.listdir(folder_path):
        if filename.endswith(".json"):
            file_path = os.path.join(folder_path, filename)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    response = data.get("response")
                    if response:
                        count_function_names_in_response(response=response, target_names=target_names_1)
                        file_count_1 += 1

                    if response and has_enable_search_yes(response):
                        count_function_names_in_response(response=response, target_names=target_names_2)
                        file_count_2 += 1

            except Exception as e:
                print(f"Error processing {filename}: {e}")


# Example usage

# folder = ("/Users/brucejia/Desktop/tool-analysis/medical-analysis-engine-final-/RESULTS_USMLE_STEP_1"
#           "/tool_using_open_book_TOP_32_DOCS")
# folder = ("/Users/brucejia/Desktop/tool-analysis/medical-analysis-engine-final-/RESULTS_USMLE_STEP_2"
#           "/tool_using_open_book_TOP_32_DOCS")
folder = ("/Users/brucejia/Desktop/tool-analysis/medical-analysis-engine-final-/RESULTS_USMLE_STEP_3"
          "/tool_using_open_book_TOP_32_DOCS")
process_folder(folder)

# Print summary
list = []
print("Function name counts:")
for name, count in target_names_1.items():
    avg = count / file_count_1 if file_count_1 > 0 else 0
    list.append(round(avg, 2))
    print(f"{name}: total = {count}, average per file = {avg:.2f}")

for name, count in target_names_2.items():
    avg = count / file_count_2 if file_count_2 > 0 else 0
    list.append(round(avg, 2))
    print(f"{name}: total = {count}, average per file = {avg:.2f}")

print(list)

print(f"\nTotal files processed: {file_count_1} for", target_names_1)
print(f"\nTotal files processed: {file_count_2} for", target_names_2)
