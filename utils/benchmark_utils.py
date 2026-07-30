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

import re
import json
import jsonlines

from utils.answer_extraction import extract_answer


def usmle_format(item):
    """
    The format the input of the Internal USMLE QA (Lindsey, Divya, and Meagan)
    :param item: the input one example
    :return full_question: the formatted question
    """
    # Start with the question part
    text = item["Question"]

    # Extract content before (A)
    before_A_match = re.search(r'^(.*?)(?=\(A\))', text, re.DOTALL)
    question = before_A_match.group(1).strip() if before_A_match else None

    # Extract content after (A) that contains all options
    after_A_match = re.search(r'\(A\)(.*)', text)
    after_A = after_A_match.group(1).strip() if after_A_match else None
    option = "(A) " + after_A

    for letter in "ABCDEFGHIJ":
        option = re.sub(rf"\({letter}\)", rf"\n{letter}.", option)

    # Add a "\n" after all the options
    option += "\n"

    return question, option


def usmle_eval(data_path):
    """
    Performance Evaluation on the Internal USMLE QA (Lindsey, Divya, and Meagan)
    :param data_path: testing dataset path
    """
    questions = []
    options = []
    answers = []

    with open(data_path, 'r', encoding="utf-8") as f:
        contents = json.loads(f.read())
        for item in contents:
            question, option = usmle_format(item)
            questions.append(question)
            options.append(option)

            # Get the label answer
            answer = extract_answer(item["Correct response"], option_range="a-jA-J")
            answers.append(answer)

    return questions, options, answers


def medqa_format(item):
    """
    The format the input of MedQA Benchmark
    :param item: the input one example
    :return full_question: the formatted question
    """
    # Start with the question part
    question = item["question"]

    # Initialize an empty string for the options
    options = ""

    # Check if 'options' is indeed a dictionary and contains items
    if isinstance(item["options"], dict) and item["options"]:
        # Retrieve all keys to handle the last key differently
        keys = list(item["options"].keys())

        # Loop through each key-value pair in the dictionary
        for key in keys:  # Iterate over all keys except the last one
            value = item["options"][key]
            # Append the key and value to the options string with a newline for all except the last one
            options += f"\n{key}. {value} "

    options = options.rstrip()
    options += "\n"

    return question, options


def medqa_eval(data_path):
    """
    Performance Evaluation on the MedQA Benchmark
    :param data_path: testing dataset path
    """
    questions = []
    options = []
    answers = []

    with open(data_path, "r+", encoding="utf-8") as f:
        for idx, item in enumerate(jsonlines.Reader(f)):
            question, option = medqa_format(item)
            questions.append(question)
            options.append(option)

            # Get the label answer
            answers.append(item["answer_idx"])

    return questions, options, answers


def pubmedqa_format(item):
    """
    The format the input of PubMedQA Benchmark
    :param item: the input one example
    :return full_question: the formatted question
    """
    # Start with the question part
    question = (
        f"Contexts: {' '.join(item['CONTEXTS'])} "
        f"Based on the above contexts, answer the following question: "
        f"{item['QUESTION']}"
    )

    return question


def pubmedqa_eval(data_path):
    """
    Performance Evaluation on the PubMedQA Benchmark
    :param data_path: testing dataset path
    """
    questions = []
    options = []
    answers = []

    with open(data_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

        # Iterate through each item and print the final decision
        for key, item in data.items():
            question = pubmedqa_format(item)
            questions.append(question)
            options.append("\nA. Yes \nB. No \nC. Maybe\n")

            # Get the label answer
            temp_ans = item["final_decision"]
            if temp_ans == "yes":
                temp_ans = 'A'
            elif temp_ans == "no":
                temp_ans = 'B'
            else:
                temp_ans = 'C'
            answers.append(temp_ans)

    return questions, options, answers


def medexpqa_format(item):
    """
    The format the input of MedExpQA Benchmark
    :param item: the input one example
    :return full_question: the formatted question
    """
    # Start with the question part
    question = item["full_question"]

    # Initialize an empty string for the options
    options = ""

    # Check if 'options' is indeed a dictionary and contains items
    if isinstance(item["options"], dict) and item["options"]:
        # Retrieve all keys to handle the last key differently
        keys = list(item["options"].keys())

        # Loop through each key-value pair in the dictionary
        for key in keys:  # Iterate over all keys except the last one
            value = item["options"][key]

            if key == "1":
                key = "A"
            elif key == "2":
                key = "B"
            elif key == "3":
                key = "C"
            elif key == "4":
                key = "D"
            elif key == "5":
                key = "E"

            if value != "None":
                # Append the key and value to the options string with a newline for all except the last one
                options += f"\n{key}. {value.rstrip('.')} "

    options = options.rstrip()
    options += "\n"

    return question, options


def medexpqa_eval(data_path):
    """
    Performance Evaluation on the MedExpQA Benchmark
    :param data_path: testing dataset path
    """
    questions = []
    options = []
    answers = []

    with open(data_path, "r+", encoding="utf-8") as f:
        for idx, item in enumerate(jsonlines.Reader(f)):
            question, option = medexpqa_format(item=item)
            questions.append(question)
            options.append(option)

            # Get the label answer
            temp_ans = item["correct_option"]
            if temp_ans == 1:
                temp_ans = 'A'
            elif temp_ans == 2:
                temp_ans = 'B'
            elif temp_ans == 3:
                temp_ans = 'C'
            elif temp_ans == 4:
                temp_ans = 'D'
            else:
                temp_ans = 'E'
            answers.append(temp_ans)

    return questions, options, answers
