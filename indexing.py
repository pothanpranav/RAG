import os
import pickle
import yaml
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from chunking import create_chunks


def build_index(config):
    chunks = create_chunks(config)
    model = SentenceTransformer(config["embedding_model"])

    texts = [c["text"] for c in chunks if c["text"].strip()]
    print('Generating embeddings')
    embeddings = model.encode_document(texts, normalize_embeddings=True, show_progress_bar=True)
    print('Generated embeddings')

    dim = embeddings.shape[1]

    quantizer = faiss.IndexFlatL2(dim)
    index = faiss.IndexIVFFlat(
        quantizer,
        dim,
        config["ivf_number_of_clusters"]
    )

    index.train(embeddings)

    index.add(embeddings)

    index.nprobe = config['ivf_nprobe']

    os.makedirs(config['data_dir'], exist_ok=True)

    faiss.write_index(index, os.path.join(config['data_dir'], config["index_path"]))

    with open(os.path.join(config['data_dir'], config["chunks_path"]), "wb") as f:
        pickle.dump(chunks, f)

    return index, chunks


def load_index(config):
    if not os.path.exists(os.path.join(config['data_dir'], config["index_path"])):
        return build_index(config)
    index = faiss.read_index(os.path.join(config['data_dir'], config["index_path"]))
    with open(os.path.join(config['data_dir'], config["chunks_path"]), "rb") as f:
        chunks = pickle.load(f)
    print('Loaded index and chunks')
    return index, chunks


if __name__ == '__main__':
    # Below code can be used to test out indexing part
    # to ensure that's error free
    with open("config.yaml") as f:
        config=yaml.safe_load(f)
    load_index(config)