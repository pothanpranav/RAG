# Advanced RAG Chatbot

This project implements an upgrade to the naive **Retrieval-Augmented Generation (RAG) chatbot** we had in Project I. 
Earlier we were only answering questions from the **Human Nutrition 2020** pdf but now we have added the following features 
to our pipeline:
- Answer to questions of three domains(nutrition/economics/other)
- For nutrition, we use nutrition pdf as KB, for economics we use investopedia dataset as kb and for other we simply forward that call to llm(so no RAG)
- This domain classification is done by LLM
- Adding Query Rewrite to modify the user query so that its more retrieval friendly
- Adding Query Expansion to generate variations of user query from different perspectives
- HyDE to generate a hypothetical answer by LLM
- Re-ranking the retrieved chunks using a cross encoder
- Making the chatbot feel more conversational by adding memory to it and summarizing chat history every few turns
- Apart from these every feature present in Project I continue to exist:
  - Recursive text chunking
  - Embedding generation using Sentence Transformers
  - Vector indexing with FAISS
  - semantic & keyword search
  - Prompt-based grounded answer generation
  - Interactive chat interface using Streamlit(which takes care of UI for us)

The goal is to provide a starting point for everyone to see how to implement feaures that
take a simple naive rag chatbot to advanced rag chatbot.

---

# Project Structure

```
rag_project/
│
├── app.py                # Streamlit frontend and main application
├── chunking.py           # Text extraction and recursive chunking logic
├── indexing.py           # Embedding generation and FAISS indexing
├── retrieval.py          # Hybrid retrieval and prompt construction
├── routing.py            # Domain classification by LLM
├── memory.py             # Making chatbot conversational
├── config.yaml           # Configuration file
├── requirements.txt      # Python dependencies
└── README.md
```

---

# Installation Guide
The steps are same as Project I
## 1. Install Conda (if not already installed)

Download and install Conda:

https://docs.conda.io/en/latest/miniconda.html

---

## 2. Create a New Environment

Create a new environment for this project:

```
conda create -n rag_proj2_env python=3.10
```

Activate the environment:

```
conda activate rag_proj2_env
```

---

## 3. Install Dependencies

Install all required packages using:

```
pip install -r requirements.txt
```

This installs libraries required for:

- PDF parsing
- embedding generation
- vector search
- keyword retrieval
- LLM inference
- Streamlit UI

---

---

## 4. Add OPENAI_API_KEY 

In config.yaml

```
openai_api_key: "<YOUR_API_KEY>"
```
---
## 5. Run the Application
Prior to running I would suggest running these two files so that the first chatbot run is not painfully slow(and you catch any errors)
Run chunking.py to download dataset and pdf and create chunks.pkl in `data_dir`:
```
python chunking.py
```
Run indexing.py to save index.faiss in `data_dir`:
```
python indexing.py
```
Finally run the Streamlit app using:

```
streamlit run app.py
```

This will start a local server and open the chatbot interface in your browser. The first run will take time, 
as it will download pdf, create embeddings for all chunks

Default address:

```
http://localhost:8501
```




