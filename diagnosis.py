#!/usr/bin/env python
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
import sys
import yaml
import json
import logging
from datetime import datetime
from argparse import ArgumentParser

from lib import framework
from utils.benchmark_utils import (
    usmle_eval,
    medqa_eval,
    medexpqa_eval,
    pubmedqa_eval,
)
from utils.utils import (
    CustomStream,
    load_config,
    create_folder,
    doc_preprocessing
)


def main(
        config,
        args,
        agent,
        backgrounds,
        options,
        answers,
        option_range
):
    """
    Main function for running the evaluation of different benchmarks using an AI agent.
    It processes documents and evaluates the performance of the agent on the given benchmark.

    :param config: dict - Configuration dictionary containing hyperparameters.
    :param args: Namespace - Arguments including mode, doc_folder, save_folder.
    :param agent: object - The AI agent used for inference and evaluation.
    :param backgrounds: list - List of background texts (e.g., questions or prompts).
    :param options: list - List of answer choices for each question.
    :param answers: list - Ground truth answers.
    :param option_range: str - Used for answer extraction
    """
    # Extract evaluation parameters from args and config
    mode = args.mode
    doc_folder = args.doc_folder
    save_folder = args.save_folder
    top_doc = config.get("top_doc")
    top_doc_batch_size = config.get("top_doc_batch_size")

    # Step 1: Preprocess and collect top documents for each input background/question
    documents = []
    for i in range(len(backgrounds)):
        # Construct the filename for the document JSON file
        docs = os.path.join(doc_folder, "question_" + str("%05d" % i) + ".json")

        # Load the JSON file and extract documents
        with open(docs, "r", encoding="utf-8") as file:
            item = json.load(file)
            docs = item["document"]

            # Preprocess the documents
            texts = doc_preprocessing(docs, top_doc, min_words=5)
            documents.append(texts)

    # Step 2: Evaluate predictions from the agent against ground truth answers
    acc = []
    for index, (background, option, answer, document) in enumerate(
            zip(backgrounds, options, answers, documents)
    ):
        # Limit document context size if the mode is not "tool_using_open_book"
        if mode != "tool_using_open_book":
            document = document[:8]

        # Step 2a: Run the agent's prediction loop
        prediction, response = agent.run_main_loop(
            mode=mode,
            background=background,
            option=option,
            option_range=option_range,
            document=document,
            top_doc_batch_size=top_doc_batch_size
        )

        # Step 2b: Compare prediction with the correct answer
        if prediction is not None:
            acc.append(prediction == answer)
        else:
            acc.append(False)

        # Step 2c: Save detailed prediction results to a JSON file
        folder_path = os.path.join(save_folder, mode + "_TOP_" + str(top_doc) + "_DOCS")
        create_folder(folder_path)  # Make sure the save directory exists
        with open(folder_path + "/question_" + str("%05d" % index) + ".json", "w") as f:
            json.dump({
                "background": background,
                "option": option,
                "ground_truth": answer,
                "prediction": prediction,
                "document": document,
                "response": response,
            }, f, indent=4)

    # Step 3: Calculate and print overall accuracy
    accuracy = sum(acc) / len(acc)
    print("The accuracy is", accuracy)


# Entry point of the script when executed
if __name__ == "__main__":
    # Example usage:
    #
    # USMLE STEP 3 Benchmark
    # python diagnosis.py --benchmark USMLE_STEP_3 --mode "tool_using_open_book" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
    # python diagnosis.py --benchmark USMLE_STEP_3 --mode "tool_using_close_book" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
    # python diagnosis.py --benchmark USMLE_STEP_3 --mode "direct_prompt" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
    # python diagnosis.py --benchmark USMLE_STEP_3 --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
    # python diagnosis.py --benchmark USMLE_STEP_3 --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_3" --save_folder "RESULTS_USMLE_STEP_3"
    #
    # USMLE STEP 2 Benchmark
    # python diagnosis.py --benchmark USMLE_STEP_2 --mode "tool_using_open_book" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
    # python diagnosis.py --benchmark USMLE_STEP_2 --mode "tool_using_close_book" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
    # python diagnosis.py --benchmark USMLE_STEP_2 --mode "direct_prompt" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
    # python diagnosis.py --benchmark USMLE_STEP_2 --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
    # python diagnosis.py --benchmark USMLE_STEP_2 --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_2" --save_folder "RESULTS_USMLE_STEP_2"
    #
    # USMLE STEP 1 Benchmark
    # python diagnosis.py --benchmark USMLE_STEP_1 --mode "tool_using_open_book" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
    # python diagnosis.py --benchmark USMLE_STEP_1 --mode "tool_using_close_book" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
    # python diagnosis.py --benchmark USMLE_STEP_1 --mode "direct_prompt" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
    # python diagnosis.py --benchmark USMLE_STEP_1 --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
    # python diagnosis.py --benchmark USMLE_STEP_1 --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_USMLE_STEP_1" --save_folder "RESULTS_USMLE_STEP_1"
    #
    # MedQA Benchmark
    # python diagnosis.py --benchmark MedQA --mode "tool_using_open_book" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
    # python diagnosis.py --benchmark MedQA --mode "tool_using_close_book" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
    # python diagnosis.py --benchmark MedQA --mode "direct_prompt" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
    # python diagnosis.py --benchmark MedQA --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
    # python diagnosis.py --benchmark MedQA --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_MedQA" --save_folder "RESULTS_MedQA"
    #
    # MedExpQA Benchmark
    # python diagnosis.py --benchmark MedExpQA --mode "tool_using_open_book" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
    # python diagnosis.py --benchmark MedExpQA --mode "tool_using_close_book" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
    # python diagnosis.py --benchmark MedExpQA --mode "direct_prompt" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
    # python diagnosis.py --benchmark MedExpQA --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
    # python diagnosis.py --benchmark MedExpQA --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_MedExpQA" --save_folder "RESULTS_MedExpQA"
    #
    # PubMedQA Benchmark
    # python diagnosis.py --benchmark PubMedQA --mode "tool_using_open_book" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
    # python diagnosis.py --benchmark PubMedQA --mode "tool_using_close_book" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
    # python diagnosis.py --benchmark PubMedQA --mode "direct_prompt" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
    # python diagnosis.py --benchmark PubMedQA --mode "direct_prompt_with_evidence" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"
    # python diagnosis.py --benchmark PubMedQA --mode "unstructured_prompt_with_evidence" --doc_folder "RERANKED_PubMedQA" --save_folder "RESULTS_PubMedQA"

    # Argument parser to get user input parameters
    parser = ArgumentParser(description='User arguments')
    parser.add_argument("--benchmark", type=str, default="USMLE_STEP_3",
                        help="Which benchmark to evaluate: USMLE_STEP_1, USMLE_STEP_2, USMLE_STEP_3, "
                             "MedQA, MedExpQA, and PubMedQA.")
    parser.add_argument("--mode", type=str, default="tool_using_open_book",
                        help="Four different modes you can choose: "
                             "direct_prompt, direct_prompt_with_evidence, "
                             "unstructured_prompt_with_evidence, "
                             "tool_using_close_book, and tool_using_open_book")
    parser.add_argument("--doc_folder", type=str, default="RERANKED_USMLE_STEP_3",
                        help="The folder contains the reranked results.")
    parser.add_argument("--save_folder", type=str, default="RESULTS_USMLE_STEP_3",
                        help="The folder to save the final prediction and responses.")
    args = parser.parse_args()

    # Load configurations from YAML file
    config = load_config(file_name="config.yml")
    benchmark_config = load_config(file_name="config_benchmark.yml")
    config.update(benchmark_config)
    model_id = config.get("model_id")
    temperature = config.get("temperature")
    top_p = config.get("top_p")
    max_tokens = config.get("max_tokens")
    api_key = config.get("api_key")
    api_base = config.get("api_base")
    num_gpus_vllm = config.get("num_gpus_vllm")
    gpu_utilization_vllm = config.get("gpu_utilization_vllm")
    max_model_len_vllm = config.get("max_model_len_vllm")
    result_dir = config.get("result_dir")
    medqa = config.get("medqa")
    pubmedqa = config.get("pubmedqa")
    usmle_step_1 = config.get("usmle_step_1")
    usmle_step_2 = config.get("usmle_step_2")
    usmle_step_3 = config.get("usmle_step_3")
    medexpqa = config.get("medexpqa")

    # Load the AI agent using the configuration settings
    agent = framework.Agent(
        model_id=model_id,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        api_key=api_key,
        api_base=api_base,
        num_gpus_vllm=num_gpus_vllm,
        gpu_utilization_vllm=gpu_utilization_vllm,
        max_model_len_vllm=max_model_len_vllm,
    )

    # Loading dataset based on the selected benchmark
    if args.benchmark == "USMLE_STEP_1":
        backgrounds, options, answers = usmle_eval(data_path=usmle_step_1)
        option_range = "a-iA-I"
    elif args.benchmark == "USMLE_STEP_2":
        backgrounds, options, answers = usmle_eval(data_path=usmle_step_2)
        option_range = "a-fA-F"
    elif args.benchmark == "USMLE_STEP_3":
        backgrounds, options, answers = usmle_eval(data_path=usmle_step_3)
        option_range = "a-fA-F"
    elif args.benchmark == "MedQA":
        backgrounds, options, answers = medqa_eval(data_path=medqa)
        option_range = "a-dA-D"
    elif args.benchmark == "MedExpQA":
        backgrounds, options, answers = medexpqa_eval(data_path=medexpqa)
        option_range = "a-eA-E"
    elif args.benchmark == "PubMedQA":
        backgrounds, options, answers = pubmedqa_eval(data_path=pubmedqa)
        option_range = "a-cA-C"
    else:
        # In case no benchmark is provided, set variables to None
        backgrounds = None
        options = None
        answers = None
        option_range = None

    # Get the current date and time for result storage
    time_now = datetime.now()

    # Create a subdirectory with the current date in the result directory
    dir = os.path.join(result_dir, time_now.strftime("%Y-%m-%d"))
    os.makedirs(dir, exist_ok=True)

    # Create a log file with the exact time as the file name
    name = time_now.strftime("%H-%M-%S.log.txt")
    path = os.path.join(dir, name)

    # Set up logging to write output to the log file
    logging.basicConfig(
        filename=path,
        level=logging.INFO,  # Adjust the log level as needed
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Redirect stdout to the custom stream for logging
    stream = CustomStream(path, sys.stdout)
    sys.stdout = stream
    print(yaml.dump(config, default_flow_style=False), '\n\n')

    # Run the evaluation using the main function
    main(
        config=config,
        args=args,
        agent=agent,
        backgrounds=backgrounds,
        options=options,
        answers=answers,
        option_range=option_range,
    )

    # Restore the default stdout
    sys.stdout = sys.__stdout__
