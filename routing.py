from openai import OpenAI


class Router:
    def __init__(self, config):
        self.client = OpenAI(api_key=config["openai_api_key"])

    def route(self, query, recent_msgs=None):

        prompt = f"""
            You are a routing assistant.

            Your task is to analyze the user's query and the recent messages in conversation history
            and categorize the user query into exactly one of three paths based on intent and required granularity:

                nutrition: Choose this if the query is related to nutrition, health, or human nutrition topics.
                economics: Choose this if the query is related to finance, economics or monetary concepts.
                general: Choose this if the query is not a question, or is unrelated to nutrition or finance, or is general conversation.

            Rules:
                - The query must be a question to use either nutrition or economics path.
                - If unsure, default to general.

            Return only one of:
            nutrition
            economics
            general

        """
        user_prompt = f'''
            Conversation History : {recent_msgs}
            Query : {query}
        '''
        llm_messages = [
            {'role': 'system','content': prompt},
            {"role": "user", "content": user_prompt}
        ]
        response = self.client.chat.completions.create(
            model="gpt-5-nano",
            messages=llm_messages
        )

        text = response.choices[0].message.content.strip()
        path = text if text == "nutrition" or text == 'economics' else 'general'
        return path

