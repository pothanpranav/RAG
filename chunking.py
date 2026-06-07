import fitz
import yaml
import re
import os
import requests
import textwrap
import random
import pickle
import numpy as np
from datasets import load_dataset
from tqdm import tqdm


def load_economics_dataset(config):
    dataset = load_dataset("ksrepo/investopedia-dataset", split='train')
    articles = []

    for i, item in enumerate(dataset):
        if len(articles) > config['max_articles']:
            break
        text = item["clean_text"]

        articles.append({
            "title": item["title"],
            "text": text
        })

    return articles


def create_economics_chunks(config):
    articles = load_economics_dataset(config)
    print('Loaded {} articles'.format(len(articles)))
    chunks = []
    chunk_id = 0

    for article in tqdm(articles):

        pieces = recursive_split(article["text"], config['chunk_size'])

        for piece in pieces:
            if piece.strip() and len(piece.split()) >= config['min_chunk_size']:
                piece = re.sub(r'(?<=\S)\s*\n\s*', ' ', piece)

                chunks.append({
                    "id": chunk_id,
                    "text": piece,
                    "start_page": None,
                    "source": "hf dataset",
                    "domain": "economics",
                    "title": article["title"]
                })

                chunk_id += 1

    return chunks


def download_pdf(pdf_path):
    r"""
    Download pdf if it doesnt exist in data directory
    :param pdf_path:
    :return:
    """
    os.makedirs(config['data_dir'], exist_ok=True)
    local_path = os.path.join(config['data_dir'], "human_nutrition.pdf")
    if not os.path.exists(local_path):
        if pdf_path.startswith("http"):
            print('Downloading Human Nutrition PDF')
            response = requests.get(pdf_path)
            with open(local_path, "wb") as f:
                f.write(response.content)
            return local_path
        else:
            raise ValueError(f"URL provided for pdf is invalid: {pdf_path}")
    return local_path


def extract_text_with_pages(pdf_path):
    r"""
    Use pymupdf to extract each pages text
    :param pdf_path: local pdf path
    :return: list of dictionary with keys 'page' and 'text'
    """
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        pages.append({
            "page_number": i + 1,
            "text": text
        })
    return pages


def split_paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def recursive_split(text, max_words, level=0):
    r"""
    Simple method to split text recursively with below prioties
    Paragraph -> Sentence(. or ? or !) -> Max Words
    :param text:
    :param max_words:
    :param level:
    :return: chunks from text
    """
    word_count = len(text.split())

    if word_count <= max_words:
        return [text]

    if level == 0:
        parts = split_paragraphs(text)

    elif level == 1:
        parts = split_sentences(text)

    else:
        words = text.split()
        return [
            " ".join(words[i:i + max_words])
            for i in range(0, len(words), max_words)
        ]

    # If split failed (only one part), go deeper
    if len(parts) == 1:
        return recursive_split(text, max_words, level + 1)

    chunks = []
    current = ""

    for part in parts:
        proposed = f"{current} {part}".strip()

        if len(proposed.split()) <= max_words:
            current = proposed
        else:

            if current.strip():
                chunks.append(current.strip())

            if len(part.split()) > max_words:
                chunks.extend(recursive_split(part, max_words, level + 1))
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current.strip())

    return chunks


def create_chunks(config):
    if os.path.exists(os.path.join(config['data_dir'],config["chunks_path"])):
        with open(os.path.join(config['data_dir'],config["chunks_path"]), "rb") as f:
            chunks = pickle.load(f)
            return chunks
    pdf_path = download_pdf(config["pdf_path"])
    pages = extract_text_with_pages(pdf_path)

    chunks = []
    chunk_id = 0

    # -------- PDF CHUNKS --------
    for page in pages:

        page_num = page["page_number"]
        text = page["text"]

        pieces = recursive_split(text, config['chunk_size'])

        for piece in pieces:
            if piece.strip() and len(piece.strip().split()) >= config['min_chunk_size']:
                piece = re.sub(r'(?<=\S)\s*\n\s*', ' ', piece)

                chunks.append({
                    "id": chunk_id,
                    "text": piece,
                    "start_page": page_num,
                    "source": "pdf",
                    "domain": "nutrition",
                    "title": "Human Nutrition"
                })

                chunk_id += 1

    print("Loading Economics subset...")
    if config.get("use_economics_subset", False):
        economics_chunks = create_economics_chunks(config)
        # Add the ids to these chunks as well
        for economic_chunk in economics_chunks:
            economic_chunk["id"] = chunk_id
            chunk_id += 1
        chunks.extend(economics_chunks)

    with open(os.path.join(config['data_dir'],config["chunks_path"]), "wb") as f:
        pickle.dump(chunks, f)
    return chunks


def get_chunk_stats(chunks):
    r"""
    Simple stats for chunk analysis
    :param chunks:
    :return:
    """
    word_lengths = []
    char_lengths = []

    for chunk in chunks:
        text = chunk["text"]
        word_lengths.append(len(text.split()))
        char_lengths.append(len(text))

    print("----- Chunk Statistics -----")

    print("\n Number of Chunks :",len(chunks))
    print("\nWord Length Stats")
    print("Average:", np.mean(word_lengths))
    print("Std Dev:", np.std(word_lengths))
    print("Min:", np.min(word_lengths))
    print("Max:", np.max(word_lengths))

    print("\nCharacter Length Stats")
    print("Average:", np.mean(char_lengths))
    print("Std Dev:", np.std(char_lengths))
    print("Min:", np.min(char_lengths))
    print("Max:", np.max(char_lengths))


def display_chunks(chunks, k=5, box_width=80):
    r"""
    Method to view a sample of chunks
    :param chunks:
    :param k:
    :param box_width:
    :return: None
    """
    sampled_chunks = random.sample(chunks, min(k, len(chunks)))
    horizontal_border = "+" + "-" * (box_width - 2) + "+"

    for idx, chunk in enumerate(sampled_chunks, 1):
        print(f"Chunk #{idx}")
        print(horizontal_border)

        # Metadata header
        meta = (
            f"Words: {len(chunk['text'].split())} | Title: {chunk['title'][:50]}"
        )
        meta_line = "| " + meta.ljust(box_width - 4) + " |"
        print(meta_line)

        print(horizontal_border)

        # Wrapped chunk text
        wrapped_text = textwrap.wrap(
            chunk["text"],
            width=box_width - 4
        )

        for line in wrapped_text:
            print("| " + line.ljust(box_width - 4) + " |")

        print(horizontal_border)
        print()  # spacing between boxes


if __name__ == '__main__':
    # Below code can be used to test out different chunking strategies
    # without going through entire retrieval process
    with open("config.yaml") as f:
        config= yaml.safe_load(f)
    chunks = create_chunks(config)
    get_chunk_stats(chunks)
    display_chunks(chunks)
