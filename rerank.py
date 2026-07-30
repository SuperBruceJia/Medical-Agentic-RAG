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
import json
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from utils.benchmark_utils import (
    usmle_eval,
    medqa_eval,
    medexpqa_eval,
    pubmedqa_eval,
)
from utils.utils import create_folder, load_config


class Encoder:
    """
    Encoder class to load the embedding model and tokenizer from Hugging Face.

    :param embed_model: The name of the embedding model to be loaded.
    :param device: The device (e.g., "cuda", "mps", or "cpu") on which the model will run.
    :return: The loaded model and tokenizer.
    """

    def __init__(self, embed_model, device):
        self.embed_model = embed_model
        self.device = device

        # Define quantization configuration for efficient model loading
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,  # Use 4-bit quantization for model weights
            bnb_4bit_compute_dtype=torch.float16,  # Use float16 for computations
            bnb_4bit_quant_type="nf4",  # Use NF4 quantization type
            bnb_4bit_use_double_quant=False,  # Typically disabled for INT4 quantization
            llm_int8_enable_fp32_cpu_offload=True  # Enable FP32 offload for CPU when using INT8
        )

        # Load the pretrained model with the specified quantization config
        self.model = AutoModelForCausalLM.from_pretrained(
            self.embed_model,
            device_map=self.device,
            trust_remote_code=True,
            quantization_config=quantization_config
        )

        # Load the tokenizer associated with the model
        self.tokenizer = AutoTokenizer.from_pretrained(self.embed_model, trust_remote_code=True)


class DenseEncoder(Encoder):
    """
    DenseEncoder class inherits from Encoder and implements relevance scoring based on a prompt format.

    :param embed_model: The name of the embedding model to be loaded.
    :param device: The device on which the model will run.
    """

    def __init__(self, embed_model, device):
        # Initialize the parent Encoder class
        Encoder.__init__(self, embed_model, device)

    def prompt_format(self, query, options):
        """
        Format the prompt for relevance scoring by combining query and options.

        :param options: List of options to select from.
        :param query: The query for which relevant documents need to be found.
        :return: A formatted prompt string.
        """
        query = query.replace('\n', ' ').strip()
        options = options.replace("\n", "").strip()
        return (f"Instruct: Given a web search query, retrieve relevant passages "
                f"that answer the query.\nQuery: {query} {options}".strip())

    def score_relevance(self, query, options, docs, batch_size=8):
        """
        Score the relevance of documents for a given query and options.

        :param query: The search query.
        :param options: List of options to select from.
        :param docs: The list of documents to be scored.
        :param batch_size: The batch size for processing the documents.
        :return: A sorted list of documents based on relevance score.
        """
        # Format the query with options
        queries = [self.prompt_format(query=query, options=options)]
        print("The query is", queries, "\n")

        # Process documents in batches for efficient computation
        all_scores = []
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i: i + batch_size]  # Get the current batch of documents
            batch_queries = queries + [doc['content'] for doc in batch_docs]

            # Tokenize the batch queries and document contents
            encodings = self.tokenizer(
                batch_queries,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=1024
            )

            input_ids = encodings['input_ids']
            attention_mask = encodings['attention_mask']

            # Get embeddings for queries and documents
            with torch.no_grad():
                outputs = self.model(
                    input_ids,
                    output_hidden_states=True,
                    attention_mask=attention_mask
                )
                embeddings = outputs.hidden_states[-1].mean(dim=1)  # Use last hidden layer
                embeddings = F.normalize(embeddings, p=2, dim=1)  # Normalize embeddings

                # Compute cosine similarity between query and document embeddings
                query_embedding = embeddings[0]  # Query embedding
                doc_embeddings = embeddings[1:]  # Document embeddings
                batch_scores = query_embedding @ doc_embeddings.T  # Cosine similarity
                all_scores.extend(batch_scores.tolist())  # Store the scores for all documents

        # Assign scores to documents and sort them in descending order
        for i, score in enumerate(all_scores):
            docs[i]['score'] = score

        docs.sort(key=lambda x: x['score'], reverse=True)  # Sort documents by relevance

        return docs


if __name__ == "__main__":
    # Example usage:
    # python rerank.py --benchmark USMLE_STEP_1 --doc_folder "RETRIEVED_USMLE_STEP_1" --save_folder "RERANKED_USMLE_STEP_1"
    # python rerank.py --benchmark USMLE_STEP_2 --doc_folder "RETRIEVED_USMLE_STEP_2" --save_folder "RERANKED_USMLE_STEP_2"
    # python rerank.py --benchmark USMLE_STEP_3 --doc_folder "RETRIEVED_USMLE_STEP_3" --save_folder "RERANKED_USMLE_STEP_3"
    # python rerank.py --benchmark MedQA --doc_folder "RETRIEVED_MedQA" --save_folder "RERANKED_MedQA"
    # python rerank.py --benchmark MedExpQA --doc_folder "RETRIEVED_MedExpQA" --save_folder "RERANKED_MedExpQA"
    # python rerank.py --benchmark PubMedQA --doc_folder "RETRIEVED_PubMedQA" --save_folder "RERANKED_PubMedQA"

    # Argument parser for command-line options
    parser = ArgumentParser(description='User arguments')
    parser.add_argument("--benchmark", type=str, default="USMLE_STEP_3",
                        help="Which benchmark to evaluate: USMLE_STEP_1, USMLE_STEP_2, USMLE_STEP_3, "
                             "MedQA, MedExpQA, and PubMedQA.")
    parser.add_argument("--doc_folder", type=str, default="FINAL_RETRIEVED_USMLE_STEP_3",
                        help="The folder contains the reranked results.")
    parser.add_argument("--save_folder", type=str, default="Final_RERANKED_USMLE_STEP_3",
                        help="The folder to save the final prediction and responses.")
    args = parser.parse_args()

    # Load configurations from a YAML file
    config = load_config(file_name="config.yml")
    benchmark_config = load_config(file_name="config_benchmark.yml")
    config.update(benchmark_config)
    reranker = config.get("reranker")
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

    # Initialize the reranker model
    encoder = DenseEncoder(reranker, "auto")

    # Process each background query and rerank the documents
    for i in range(len(backgrounds)):
        print("Processing Item ", i)
        docs = os.path.join(args.doc_folder, "question_" + str("%05d" % i) + ".json")

        # Load documents
        with open(docs, "r", encoding="utf-8") as file:
            item = json.load(file)
            all_doc = item["document"]
            documents = encoder.score_relevance(
                query=backgrounds[i],
                options=options[i],
                docs=all_doc,
            )

        # Create the save folder if it doesn't exist
        create_folder(args.save_folder)

        # Save the processed and reranked documents
        with open(os.path.join(args.save_folder, "question_" + str("%05d" % i) + ".json"), "w") as f:
            json.dump({
                "question": backgrounds[i],
                "option": options[i],
                "ground_truth": answers[i],
                "document": documents
            }, f, indent=4)
