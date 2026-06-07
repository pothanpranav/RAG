import os
import json
from openai import OpenAI


class Memory:
    def __init__(self, config, file_path="chat_history.json"):
        self.file_path = file_path
        self.memory_recent_k = config['memory_recent_k']
        self.llm_summarizer = config['llm_model']
        self.min_messages_for_summary = config['min_message_for_summary']
        self.client = OpenAI(api_key=config["openai_api_key"])

    def load(self):
        if not os.path.exists(self.file_path):
            return []
        with open(self.file_path, "r") as f:
            return json.load(f)

    def save(self, messages):
        with open(self.file_path, "w") as f:
            json.dump(messages, f, indent=2)

    def get_recent(self, messages):
        # just putting this in a method so that memory_recent_k is only accessed from this file
        return messages[-self.memory_recent_k:] \
            if len(messages) >= self.memory_recent_k else messages

    def summarize(self, messages):
        if len(messages) < self.min_messages_for_summary:
            return ""

        text = "\n".join(
            [f"{m['role']}: {m['content']}" for m in messages[:-self.memory_recent_k]]
        )

        prompt = f"""
        Summarize the following conversation briefly 
        in not more than 50 words preserving 
        key facts and context.

        {text}
        """

        response = self.client.chat.completions.create(
            model=self.llm_summarizer,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.choices[0].message.content.strip()

    def clear(self):
        if os.path.exists(self.file_path):
            os.remove(self.file_path)