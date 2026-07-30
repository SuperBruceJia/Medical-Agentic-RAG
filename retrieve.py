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
#
# MedRAG ACKNOWLEDGEMENT
# Benchmarking Retrieval-Augmented Generation for Medicine
# MedRAG Toolkit: https://github.com/Teddy-XiongGZ/MedRAG
# MedRAG Database: https://huggingface.co/datasets/MedRAG
# PubMed Abstract: https://huggingface.co/datasets/MedRAG/pubmed
# Wikipedia: https://huggingface.co/datasets/MedRAG/wikipedia
#
####################################################################################
#
# SPECIAL NOTICE
# THE CODES ARE PROVIDED AND OPEN-SOURCED BY GUANGZHI XIONG (TEDDY)
# https://github.com/Teddy-XiongGZ/MedRAG/blob/main/src/medrag.py
# THE CODES ARE MODIFIED BY THE TEAM FROM THE KOLACHALAMA LAB AT BOSTON UNIVERSITY
#
####################################################################################

import os
import json
from argparse import ArgumentParser

from utils.benchmark_utils import (
    usmle_eval,
    medqa_eval,
    medexpqa_eval,
    pubmedqa_eval,
)
from utils.utils import create_folder, load_config
from database.rag import RetrievalSystem, DocExtracter


class MedRAG:
    """
    MedRAG is a Retrieval-Augmented Generation (RAG) system designed for medical question answering.
    It retrieves relevant snippets from a medical corpus and returns them as context for answering questions.
    """

    def __init__(
            self,
            rag=True,  # Flag to enable/disable RAG mode
            retriever_name="SPECTER",  # Name of the retriever model
            corpus_name="MedCorp",  # Name of the corpus used for retrieval
            db_dir="./corpus",  # Directory where the corpus database is stored
            cache_dir=None,  # Cache directory for storing temporary retrieval results
            corpus_cache=False,  # Flag to enable/disable corpus caching
            HNSW=False  # Flag to enable/disable HNSW (Hierarchical Navigable Small World) indexing
    ):
        self.rag = rag
        self.retriever_name = retriever_name
        self.corpus_name = corpus_name
        self.db_dir = db_dir
        self.cache_dir = cache_dir
        self.docExt = None

        # Initialize the retrieval system
        self.retrieval_system = RetrievalSystem(
            self.retriever_name,
            self.corpus_name,
            self.db_dir,
            cache=corpus_cache,
            HNSW=HNSW
        )

        # Set the answer retrieval function
        self.answer = self.medrag_answer

    def medrag_answer(
            self,
            question,
            options=None,
            k=32,  # Number of snippets to retrieve
            snippets=None,
            snippets_ids=None,
            **kwargs
    ):
        """
        Retrieves relevant snippets from the medical corpus to answer the given question.
        :param question: The medical question to be answered.
        :param options: Optional answer choices (if applicable).
        :param k: Number of snippets to retrieve.
        :param snippets: Pre-selected snippets to use instead of retrieving new ones.
        :param snippets_ids: IDs of specific snippets to retrieve from the database.
        :return: A tuple containing retrieved snippets and their corresponding scores.
        """
        # Combine the question with options if provided
        question = question.replace('\n', ' ')
        question += " " + options.replace('\n', '')
        print("The content for retrieval:\n", [question], "\n")

        # If pre-selected snippets are provided, use them directly
        if snippets is not None:
            retrieved_snippets = snippets[:k]
            scores = []
        elif snippets_ids is not None:
            # If snippet IDs are provided, extract them from the document database
            if self.docExt is None:
                self.docExt = DocExtracter(db_dir=self.db_dir, cache=True, corpus_name=self.corpus_name)
            retrieved_snippets = self.docExt.extract(snippets_ids[:k])
            scores = []
        else:
            # Otherwise, retrieve snippets using the retrieval system
            assert self.retrieval_system is not None
            retrieved_snippets, scores = self.retrieval_system.retrieve(question, k=k)

        return retrieved_snippets, scores


if __name__ == "__main__":
    # Example usage:
    # python retrieve.py --benchmark USMLE_STEP_1 --save_folder "RETRIEVED_USMLE_STEP_1"
    # python retrieve.py --benchmark USMLE_STEP_2 --save_folder "RETRIEVED_USMLE_STEP_2"
    # python retrieve.py --benchmark USMLE_STEP_3 --save_folder "RETRIEVED_USMLE_STEP_3"
    # python retrieve.py --benchmark MedQA --save_folder "RETRIEVED_MedQA"
    # python retrieve.py --benchmark MedExpQA --save_folder "RETRIEVED_MedExpQA"
    # python retrieve.py --benchmark PubMedQA --save_folder "RETRIEVED_PubMedQA"

    # Argument parser for command-line options
    parser = ArgumentParser(description='User arguments')
    parser.add_argument("--benchmark", type=str, default="USMLE_STEP_3",
                        help="Which benchmark to evaluate: USMLE_STEP_1, USMLE_STEP_2, USMLE_STEP_3, "
                             "MedQA, MedExpQA, and PubMedQA.")
    parser.add_argument("--save_folder", type=str, default="Final_RESULTS_RERANKED_USMLE_STEP_3",
                        help="The folder to save the final prediction and responses.")
    args = parser.parse_args()

    # Load configuration file
    config = load_config(file_name="config.yml")
    benchmark_config = load_config(file_name="config_benchmark.yml")
    config.update(benchmark_config)
    retriever = config.get("retriever")
    top_k = config.get("top_k")
    corpus = config.get("corpus")
    medqa = config.get("medqa")
    pubmedqa = config.get("pubmedqa")
    usmle_step_1 = config.get("usmle_step_1")
    usmle_step_2 = config.get("usmle_step_2")
    usmle_step_3 = config.get("usmle_step_3")
    medexpqa = config.get("medexpqa")

    # Load the appropriate benchmark dataset based on the selected benchmark
    if args.benchmark == "USMLE_STEP_1":
        backgrounds, options, answers = usmle_eval(data_path=usmle_step_1)
    elif args.benchmark == "USMLE_STEP_2":
        backgrounds, options, answers = usmle_eval(data_path=usmle_step_2)
    elif args.benchmark == "USMLE_STEP_3":
        backgrounds, options, answers = usmle_eval(data_path=usmle_step_3)
    elif args.benchmark == "MedQA":
        backgrounds, options, answers = medqa_eval(data_path=medqa)
    elif args.benchmark == "MedExpQA":
        backgrounds, options, answers = medexpqa_eval(data_path=medexpqa)
    elif args.benchmark == "PubMedQA":
        backgrounds, options, answers = pubmedqa_eval(data_path=pubmedqa)
    else:
        backgrounds = None
        options = None
        answers = None

    # Initialize MedRAG retrieval system
    documents = []
    medrag = MedRAG(rag=True, retriever_name=retriever, corpus_name=corpus, db_dir="./corpus")
    # Iterate through the dataset and retrieve relevant snippets
    for index, (question, option, answer) in enumerate(zip(backgrounds, options, answers)):
        snippets, scores = medrag.medrag_answer(question=question, options=option, k=top_k)

        # Structure the retrieved snippets into a JSON-compatible format
        document = [
            {
                "id": snippet["id"],
                "title": snippet["title"],
                "content": snippet["content"],
                "score": scores[i]
            } for i, snippet in enumerate(snippets)
        ]

        # Create a folder for saving results if it doesn't exist
        create_folder(args.save_folder)

        # Save the retrieved results and ground truth answers to a JSON file
        with open(os.path.join(args.save_folder, "question_" + str("%05d" % index) + ".json"), "w") as f:
            json.dump({
                "question": question,
                "option": option,
                "document": document,
                "ground_truth": answer
            }, f, indent=4)
