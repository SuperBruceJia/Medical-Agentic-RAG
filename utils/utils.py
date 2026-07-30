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

import os
import re
import json
import random
import string
import time
import requests
import yaml

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

nltk.download('punkt')


def doc_preprocessing(docs, top_doc, min_words=3):
    """
    Extracts and joins only the complete and meaningful sentences from a potentially incomplete paragraph.

    Rules applied:
    - A sentence must end with '.', '!', or '?' to be considered.
    - The first sentence must start with a capital letter (to exclude trailing fragments).
    - The last sentence must contain at least `min_words` tokens.
    - Extra internal whitespace is removed in the final output.

    :param docs: list - A list of dictionaries, each representing a document with 'content' and other metadata
    :param top_doc: int - The number of top documents (by score) to return
    :param min_words: int - Minimum number of words required for the last sentence to be included
    :return texts: list - A list containing cleaned and normalized paragraphs made of complete sentences
    """

    # Step 1: Remove duplicate documents based on the 'content' field
    unique_documents = []
    seen_texts = set()  # Set to track already seen content strings
    for doc in docs:
        if doc['content'] not in seen_texts:
            unique_documents.append(doc)      # Keep unique document
            seen_texts.add(doc['content'])    # Mark content as seen

    # Step 2: Sort documents by their 'score' in descending order
    unique_documents = sorted(unique_documents, key=lambda x: x['score'], reverse=True)

    # Step 3: Clean each document's content using sentence-level rules
    cleaned_docs = []
    for doc in unique_documents:
        new_doc = doc.copy()  # Make a copy to avoid modifying the original input

        # Tokenize content into sentences
        sentences = sent_tokenize(doc.get("content", ""))

        # If no sentences are found, return an empty string (skip this document)
        if not sentences:
            return ""

        cleaned = []  # List to hold valid sentences
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()  # Trim whitespace

            # Skip sentence if it doesn't end with '.', '!', or '?'
            if not sentence.endswith(('.', '!', '?')):
                continue

            # Skip the first sentence if it doesn't start with an uppercase letter
            if i == 0 and not sentence[0].isupper():
                continue

            # Skip the last sentence if it has fewer than `min_words` tokens
            if i == len(sentences) - 1 and len(word_tokenize(sentence)) < min_words:
                continue

            # Sentence passed all checks — add it to the list
            cleaned.append(sentence)

        # Step 4: Rejoin the cleaned sentences into a single string
        cleaned = " ".join(cleaned)

        # Normalize any excessive whitespace (e.g., tabs, newlines, multiple spaces)
        new_doc["content"] = re.sub(r'\s+', ' ', cleaned).strip()

        # Add cleaned document to the list
        cleaned_docs.append(new_doc)

    # Step 5: Build the final list of formatted strings for top N documents
    texts = [
        f"ID: {i['id'].split('_')[0]}, Content: {i['content']}"
        for i in cleaned_docs[:top_doc]
    ]

    return texts


def load_config(file_name):
    """
    Load parameters and path from the YAML file
    :param file_name: the name of the YAML file
    :return config: The configuration info
    """
    fopen = open(file_name)
    config = yaml.load(fopen, Loader=yaml.FullLoader)
    fopen.close()

    return config


class CustomStream:
    """
    Save all the running logs
    """

    def __init__(self, filename, console_stream):
        self.filename = filename
        self.console_stream = console_stream

    def write(self, text):
        with open(self.filename, 'a') as file:
            file.write(text)
        self.console_stream.write(text)

    def flush(self):
        pass


# Function to fetch citation data from PubMed API with retry logic
def fetch_citation_data(pmcid, retries=100, timeout=300):
    if pmcid == "0":
        return None

    url = f"https://api.ncbi.nlm.nih.gov/lit/ctxp/v1/pmc/?format=citation&id={pmcid}"
    # Retry loop
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)  # Add timeout for hanging requests
            if response.status_code == 200:
                return response.json()
            # else:
            #     print(f"Error: Received status code {response.status_code} for PMCID: {pmcid}")
        except requests.exceptions.RequestException as e:
            print(f"Attempt {attempt + 1} failed for PMCID: {pmcid}. Error: {e}")
            time.sleep(1)  # Wait 1 second before retrying

    # Return None if all retries failed
    print(f"Skipping PMCID: {pmcid} after {retries} failed attempts.")
    return None


def extract_title(citation: str) -> str:
    match = re.search(r'“(.*?)”', citation)
    return match.group(1) if match else None


def create_folder(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Folder '{folder_path}' created successfully.")


def parse_name_arguments(input_text):
    results = []

    # Match all JSON objects starting with "name"
    json_matches = re.findall(r'{"name":.*?}}', input_text, re.DOTALL)

    for json_str in json_matches:
        try:
            data = json.loads(json_str)
            name = data.get("name")
            parameters = data.get("parameters")
            results.append({"name": name, "parameters": parameters})
        except json.JSONDecodeError:
            continue

    return results


def generate_random_id(length=9):
    characters = string.ascii_letters + string.digits
    random_id = ''.join(random.choice(characters) for _ in range(length))

    return random_id


def extract_analysis_tags(text):
    matches = re.findall(r"(<analysis>.*?</analysis>)", text, re.DOTALL)

    return matches if matches else None


def split_paragraph(paragraph):
    sentences = re.split(r'(?<=[.!?])\s+', paragraph.strip())
    last_sentence = sentences[-1] if sentences else ''
    other_sentences = ' '.join(sentences[:-1]) if len(sentences) > 1 else ''

    return other_sentences, last_sentence
