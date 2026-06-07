import streamlit as st
import yaml
from openai import OpenAI
from indexing import load_index
from retrieval import Retriever, build_prompt
from routing import Router
from memory import Memory


# Streamlit is the framework we are using to build the web UI
# for our RAG chatbot. So it takes care of rendering UI
# and user input, and displaying responses.


def load_config(config_path):
    r"""
    Simply loads the config file hardcoded to be config.yaml
    for now.
    Config contains all tunable parameters
    :return:
    """
    with open(config_path) as f:
        return yaml.safe_load(f)

@st.cache_resource
def init_system(config):
    r"""
    Method that loads or creates(if first run) the
    chunks and FAISS IVF index.
    Caching this so that we load it only once
    :return:
    """
    index, chunks = load_index(config)
    retriever = Retriever(index, chunks, config)
    return retriever

# This defines page like:
# what title you want to the page to have
# whether layout is centered or wide
# favicon
st.set_page_config(page_title="RAG Chatbot", layout="wide")

# Setting <h1> of the page
st.title("Nutrition RAG Chatbot")

cfg_path = 'config.yaml'
cfg = load_config(cfg_path)
client = OpenAI(api_key=cfg['openai_api_key'])

# router will take care of figuring out domain of query
# Domain will be one of the below
# 1. nutrition (handled by RAG)
# 2. economics (handled by RAG)
# 3. general (handled by simple LLM call)
router = Router(cfg)

# instantiating memory which will do two things for us:
# 1. give access to recent messages
# 2. after few messages (have llm summarize the conversation)
memory = Memory(cfg)

# Clear chat button to play with demo easily
# Clearing chat ensures that the chat_history.json is deleted
if st.button("Clear Chat"):
    memory.clear()
    st.session_state.messages = []
    st.rerun()
retriever = init_system(cfg)


# Session state allows us to persist variables
# such as chat history across reruns.
if "messages" not in st.session_state:
    # We load from memory our last conversation
    st.session_state.messages = memory.load()

# Loop through stored messages and render them
# in the chat interface.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# st.chat_input creates a message box at the bottom
# of the screen where the user types their question.
query = st.chat_input("Ask a question")

# When user submits a question
if query:

    # In the session state update the query asked by user
    st.session_state.messages.append({"role": "user", "content": query})

    # Display the query on UI
    with st.chat_message("user"):
        st.markdown(query)

    # Retrieval and Generation step
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if cfg.get("use_memory", False):
                recent_msgs = memory.get_recent(st.session_state.messages)
                # summary is non-empty only if conversation has more than N(default 6) messages
                summary = memory.summarize(st.session_state.messages)
            else:
                recent_msgs = []
                summary = ""

            # Figure out the domain
            if cfg.get("use_routing", False):
                route = router.route(query, recent_msgs)
            else:
                route = 'general'
            print(f'Route chosen : {route}')
            if route == 'general':
                # Want short responses from my general llm call
                llm_messages = [
                    {
                        'role' : 'system',
                        'content' : '''Given previous messages respond to the new
                                message from user in very brief. 
                                Not more than 50 words.
                        '''
                    }
                ]
                user_query = f'''
                            New Message : {query}
                        '''

                llm_messages.extend(recent_msgs)
                llm_messages.extend([{"role": "user", "content": user_query}])
                response = client.chat.completions.create(
                    model=cfg["llm_model"],
                    messages=llm_messages,
                )
                answer = response.choices[0].message.content
                contexts = []

            else:
                # This conditional blocks all project II changes(if False in config)
                # the else part of this is just naive rag with hybrid search
                if cfg.get("use_advanced_rag", False):
                    print('Using Advanced RAG')
                    contexts = retriever.retrieve_advanced(
                        query,
                        domain=route,
                        recent_messages=recent_msgs,
                    )
                else:
                    print('Using Naive RAG')
                    contexts = retriever.hybrid_search(query)

                # Given retrieved contexts and query create prompt(This is user content)
                qa_prompt = build_prompt(query, contexts)
                llm_messages = [
                    {
                        "role": "system",
                        "content":
                            "You are a QA assistant. Answer ONLY using the CONTEXT provided. " +
                            "If the answer is not present, say: 'I couldn’t find this in the provided document.' " +
                            "Cite appropriate source number like [1],[2] (only number without the text 'source')  next to each claim." +
                            "If the answer is not present, dont include any citations."
                    }
                ]

                # uncomment this block to add summary if it exists
                # if summary:
                #     llm_messages.append({
                #         "role": "user",
                #         "content": f"Conversation summary: {summary}"
                #     })

                # uncomment this block to add recent chat
                # llm_messages.extend(recent_msgs)

                # add current question
                llm_messages.append({
                    "role": "user",
                    "content": qa_prompt
                })
                response = client.chat.completions.create(
                    model=cfg["llm_model"],
                    messages=llm_messages,
                )
                answer = response.choices[0].message.content

        # Show answer in chat
        st.markdown(answer)

        if contexts:
            with st.expander("Sources"):
                for idx, c in enumerate(contexts):
                    if c["source"] == "pdf":
                        src = f"Page {c['start_page']}"
                    else:
                        src = f"{c['title']}"
                    st.write(f"[{idx + 1}] - {src}: {c['text'][:120]}...")
    # Update session_state
    st.session_state.messages.append({"role": "assistant", "content": answer})
    # update memorty as well
    memory.save(st.session_state.messages)