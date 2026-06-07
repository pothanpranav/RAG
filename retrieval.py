import yaml
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import nltk
import re
import textwrap
from nltk.corpus import stopwords
from sentence_transformers import CrossEncoder
from openai import OpenAI

STOPWORDS = set(stopwords.words("english"))



def build_prompt(question, contexts):
    r"""
    Method that curates the prompt for llm with question and context.
    This is the user prompt.
    System prompt is set from app.py
    :param question:
    :param contexts:
    :return: user prompt for llm
    """

    context_text = ""
    for idx, c in enumerate(contexts):
        if c["source"] == "pdf":
            source_info = f"Page {c['start_page']}"
        else:
            source_info = f"Title: {c['title']}"

        context_text += f"([Source {idx + 1}] - {source_info})\n {c['text']}\n\n"

    prompt = f"""                
                Context:
                {context_text}
                
                Question:
                {question}
            """
    return prompt


class Retriever:
    r"""
    Class which performs the following responsibilities:
    1. Instantiate embedding model for semantic search
    2. Create corpus of words(removing stopwords) for keyword search
    3. Set all config keys to know which feature to enable
    """
    def __init__(self, index, chunks, config):

        self.index = index
        self.chunks = chunks
        self.model = SentenceTransformer(config["embedding_model"])

        # create clean corpus
        corpus = self.preprocess_for_bm25(chunks)
        self.bm25 = BM25Okapi(corpus)
        self.top_k = config["top_k"]
        self.client = OpenAI(api_key=config["openai_api_key"])
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        # Set which features to enable
        self.max_expanded_queries = config['max_expanded_queries']
        self.use_query_rewrite = config.get("use_query_rewrite", False)
        self.use_multi_query = config.get("use_multi_query", False)
        self.use_hyde = config.get("use_hyde", False)
        self.use_rerank = config.get("use_rerank", False)

    def rewrite_query(self, query, recent_messages=[]):
        rewrite_prompt = f"""
                You are a query rewriting system for a Retrieval-Augmented Generation (RAG) pipeline.
                    Given:
                        - Chat history (previous user and assistant messages) which could be empty
                        - user query

                    Your task is to rewrite the query into a clear, 
                    standalone search query optimized for semantic and keyword retrieval.

                    Guidelines:
                        1. Resolve references using chat history (e.g., "it", "that", "they").
                        2. Infer missing context if the query is vague.
                        3. Remove conversational filler (e.g., "can you", "tell me", "I was wondering").
                        4. Preserve all important entities, technical terms, and constraints.
                        5. Add missing keywords only if necessary to improve retrieval.
                        6. Keep the query concise but information-dense.

                    Constraints:
                        - If the query is already clear and standalone, return it unchanged.
                        - Output ONLY the rewritten query. No explanations.
                """
        user_prompt = f"""
                        Chat History : {recent_messages}
                        Query : {query}
                    """
        response = self.client.chat.completions.create(
            model="gpt-5-nano",
            messages=[{"role": "system", "content": rewrite_prompt},
                      {"role": "user", "content": user_prompt}]
        )

        return response.choices[0].message.content.strip()

    def generate_queries(self, query):
        expansion_prompt = f"""
            You are a query expansion system for a Retrieval-Augmented Generation (RAG) pipeline.
            
            Given a user question, generate exactly {self.max_expanded_queries} diverse search queries to improve retrieval recall.

            Guidelines:
                1. Each query must preserve the original intent.
                2. Ensure diversity and do not repeat queries
                3. Use synonyms, related terms, and alternative phrasing to cover different semantic variations.
                4. Keep queries concise and optimized for both semantic and keyword search.

            Constraints:
                - Output JUST the 3 queries.
                - Each query on a new line.
        """

        user_prompt = f"""
              Question : {query}
        """
        response = self.client.chat.completions.create(
            model="gpt-5-nano",
            messages=[{"role": "system", "content": expansion_prompt},
                      {"role": "user", "content": user_prompt}]
        )
        queries = response.choices[0].message.content.split("\n")
        queries = [q.strip() for q in queries if q.strip()]

        return queries[:self.max_expanded_queries]

    def hyde_query(self, query):
        prompt = f"""
            Generate a short passage that answers the query for use in retrieval.
            Write in an encyclopedic style (like Wikipedia), including key terms, 
            related concepts, and important details.

            Do not use conversational language.
            Keep it concise (4–6 sentences) but information-dense.

            Output only the passage.

            Question: {query}
        """

        response = self.client.chat.completions.create(
            model="gpt-5-nano",
            messages=[{"role": "user", "content": prompt}]
        )

        return response.choices[0].message.content.strip()

    def preprocess_for_bm25(self, chunks):
        tokenized_chunks = []
        for chunk in chunks:
            preprocessed_chunk = self.preprocess_tokens_for_bm25(chunk['text'])
            tokenized_chunks.append(preprocessed_chunk)
        return tokenized_chunks

    def preprocess_tokens_for_bm25(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        words = text.split()
        words = [w for w in words if w not in STOPWORDS]
        return words

    def filter_by_domain(self, domain):
        if domain == "other":
            return self.chunks

        return [c for c in self.chunks if c["domain"] == domain]

    def semantic_search(self, query, return_scores=False):
        q_emb = self.model.encode_query([query], normalize_embeddings=True)
        scores, vec_idx = self.index.search(np.array(q_emb), self.top_k)
        scores = [(1.0-score.item()*score.item()*0.5) for score in scores[0]]
        results = [self.chunks[i] for i in vec_idx[0]]
        if return_scores:
            return results, scores
        else:
            return results

    def get_bm25_scores(self, query):
        tokenized_query = self.preprocess_tokens_for_bm25(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        return bm25_scores

    def keyword_search(self, query):
        bm25_scores = self.get_bm25_scores(query)
        bm25_idx = np.argsort(bm25_scores)[-self.top_k:]
        results = [self.chunks[i] for i in bm25_idx]
        return results

    def hybrid_search(self, query):

        q_emb = self.model.encode_query([query], normalize_embeddings=True)
        _, vec_idx = self.index.search(np.array(q_emb), self.top_k // 2)

        vec_set = set(vec_idx[0])

        bm25_scores = self.get_bm25_scores(query)
        bm25_idx = np.argsort(bm25_scores)[-self.top_k // 2:]
        bm25_set = set(bm25_idx)

        combined = list(vec_set.union(bm25_set))

        results = [self.chunks[i] for i in combined]

        return results[:self.top_k]

    def multi_query_retrieval(self, queries, domain='nutrition'):

        filtered_chunks = [chunk for chunk in self.chunks if chunk['domain'] == domain]
        # Dumb way to do the metadata filtering
        chunk_id_to_idx = {c["id"]: i for i, c in enumerate(self.chunks)}

        valid_indices = set(chunk_id_to_idx[c["id"]] for c in filtered_chunks)

        all_indices = set()

        for q in queries:
            q_emb = self.model.encode_query([q], normalize_embeddings=True)
            _, vec_idx = self.index.search(np.array(q_emb), self.top_k)

            bm25_scores = self.get_bm25_scores(q)
            bm25_idx = np.argsort(bm25_scores)[-self.top_k:]

            combined = set(vec_idx[0]).union(set(bm25_idx))

            # filter here
            combined = [i for i in combined if i in valid_indices]

            all_indices.update(combined)

        results = [self.chunks[i] for i in all_indices]

        return results

    def rerank(self, query, candidates, top_k=5):
        pairs = [[query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs)
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:top_k]]

    def retrieve_advanced(self, query, domain="nutrition", recent_messages =[]):
        queries = [query]

        # Query Rewrite
        if self.use_query_rewrite:
            rewritten_query = self.rewrite_query(query, recent_messages)
            queries = [rewritten_query]
            print(f'Original Query : {query}')
            print(f'Rewritten Query : {rewritten_query}')

        # Query Expansion
        if self.use_multi_query:
            expanded = self.generate_queries(queries[0])
            print(f'Expanded Queries : {expanded}')
            queries.extend(expanded)

        # HyDE
        if self.use_hyde:
            hyde_doc = self.hyde_query(queries[0])
            # Wrap the string to a width of 40 characters
            wrapped_string = textwrap.fill(hyde_doc, width=50)
            print(f'Hyde Doc : {wrapped_string}')
            queries.append(hyde_doc)

        # Multi Query Retrieval
        candidates = self.multi_query_retrieval(queries, domain)

        # Re-rank
        if self.use_rerank:
            candidates = self.rerank(queries[0], candidates, top_k=self.top_k)

        else:
            candidates = candidates[:self.top_k]

        return candidates

if __name__ == '__main__':
    from indexing import load_index

    # Below code can be used to test embedding/chunking/retrieval quality
    # by manually looking at what chunks are retrived for different
    # questions
    with open("config.yaml") as f:
        config= yaml.safe_load(f)
    index, chunks = load_index(config)
    retriever = Retriever(index, chunks, config)
    print('\n--------Working on Re-writing---------\n')
    query = "how is software x"
    rewritten_query = retriever.rewrite_query(query)
    print(f'Original Query : {query}')
    print(f'Re-written Query : {rewritten_query}')
    print('\n--------Working on expanding query---------\n')
    query = 'What happens if I lack vitamin B12 ?'
    queries = retriever.generate_queries(query)
    print(f'Original Query : {query}')
    print(f'Expanded Queries : {queries}')
    print('\n--------Working on HyDE---------\n')
    doc = retriever.hyde_query("how often can i work from home")
    import textwrap
    # Wrap the string to a width of 40 characters
    wrapped_string = textwrap.fill(doc, width=50)
    print(wrapped_string)
    print('\n--------Working on Multi Query Retrieval---------\n')
    query = 'what are symptoms of pellagra ?'
    candidates = retriever.multi_query_retrieval(queries=[query], domain='nutrition')
    for candidate in candidates:
        print(candidate)
    candidates = retriever.rerank(query, candidates, top_k=5)
    print('\n--------Working on Re-ranking---------\n')
    for candidate in candidates:
        print(candidate)
