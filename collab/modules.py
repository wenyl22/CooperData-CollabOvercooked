import openai
from rich import print as rprint
import time
from typing import Union
from .utils import convert_messages_to_prompt, retry_with_exponential_backoff
import pandas as pd
import os
import numpy as np
from scipy import spatial
import sys
import os
import tiktoken
from transformers import AutoTokenizer
import openai
from .web_util import output_to_port, listen_to_server, username_record
import litellm

# cwd = os.getcwd()
# gpt4_key_file = os.path.join(cwd, "openai_key.txt")
# deepseek_key_file = os.path.join(cwd, "deepseek_key.txt")

# with open(gpt4_key_file, "r") as f:
#     context = f.read()

# statistics_dict = {
#     "total_timestamp": [],
#     "total_order_finished": [],
#     "total_score": 0,
#     "total_action_list": [[], []],
#     "content": [],
# }

# turn_statistics_dict = {
#     "timestamp": 0,
#     "order_list": [],
#     "actions": [],
#     "map": "",
#     "full_traj":[],
#     "partner_full_traj": [], 
#     "statistical_data": {
#         "score": 0,
#         "communication": [
#             {"call": 0, "turn": [], "costs": []},
#             {"call": 0, "turn": [], "costs": []},
#         ],
#         "error": [
#             {
#                 "format_error": {"error_num": 0, "error_message": []},
#                 "validator_error": {"error_num": 0, "error_message": []},
#             },
#             {
#                 "format_error": {"error_num": 0, "error_message": []},
#                 "validator_error": {"error_num": 0, "error_message": []},
#             },
#         ],
#         "error_correction": [
#             {
#                 "format_correction": {"correction_num": 0, "correction_costss": []},
#                 "validator_correction": {
#                     "correction_num": 0,
#                     "reflection_obtain": [],
#                     "correction_costss": [],
#                 },
#             },
#             {
#                 "format_correction": {"correction_num": 0, "correction_costss": []},
#                 "validator_correction": {
#                     "correction_num": 0,
#                     "reflection_obtain": [],
#                     "correction_costss": [],
#                 },
#             },
#         ],
#     },
#     "content": {
#         "observation": [[], []],
#         "reflection": [[], []],
#         "content": [[], []],
#         "action_list": [[], []],
#         "original_log": "",
#     },
# }

# LLM models
tokenizer, model = None, None
sys.path.append(os.getcwd())
EMBEDDING_MODEL = "text-embedding-3-small"


class Module(object):
    """
    This module is responsible for communicating with LLMs.
    """

    def __init__(
        self,
        role_messages,
        model="gpt-3.5-turbo-0301",
        model_dirname="~/",
        local_server_api="http://localhost:8000/v1",
        retrival_method="recent_k",
        K=3,
    ):

        self.model = model
        self.model_dirname = model_dirname
        self.local_server_api = local_server_api
        self.retrival_method = retrival_method
        self.K = K

        self.chat_model = True if "gpt" in self.model else False
        self.instruction_head_list = role_messages
        # a dynamic changed dialog_history used for generating  different input for each failure
        self.dialog_history_list = []
        # save the dialog_history of meetting first failture
        self.dialog_history_list_storage = []
        self.current_user_message = None
        self.cache_list = None
        self.experience = []
        self.embedding = None
        self.current_timestep = None

    def load_embedding(self):
        df = pd.read_csv(os.getcwd() + "/data/embedding_" + self.name.lower() + ".csv")
        df["embedding"] = df.embedding.apply(eval).apply(np.array)
        self.embedding = df

    def add_msgs_to_instruction_head(self, messages: Union[list, dict]):
        if isinstance(messages, list):
            self.instruction_head_list += messages
        elif isinstance(messages, dict):
            self.instruction_head_list += [messages]

    def add_msg_to_dialog_history(self, message: dict):
        self.dialog_history_list.append(message)

    def get_cache(self) -> list:
        if self.retrival_method == "recent_k":
            if self.K > 0:
                return self.dialog_history_list[-self.K :]
            else:
                return []
        else:
            return None

    def query_messages(self, rethink) -> list:
        sytem_message = [
            {
                "role": "system",
                "content": "You are an intelligent agent planner, you need to generate output and plan in the specified format according to the game rules and environmental status.\n" + self.instruction_head_list[0]["content"] 
            }
        ]
        query = sytem_message + [
            {
                "role": "user",
                "content": "<input>\n" + self.current_user_message["content"],
            }
        ]
        return query

    @retry_with_exponential_backoff
    def query(
        self,
        key,
        proxy,
        stop=None,
        temperature=1.0,
        debug_mode="Y",
        trace=True,
        rethink=False,
        map="",
    ):
        # example should be sorted by its embedding with current input
        rec = self.K
        messages = self.query_messages(rethink)
        self.cache_list = self.get_cache()

        if trace == False and not rethink:
            messages[len(messages) - 1][
                "content"
            ] += " Based on the failure explanation and scene description, analyze and plan again."

        self.K = rec
        response = None

        get_response = False
        retry_count = 0

        while not get_response:
            if retry_count > 1:
                rprint("[red][ERROR][/red]: Query GPT failed for over 3 times!")
                self.current_user_message["content"] = self.current_user_message["content"][:-40]
                print(self.model)
                return "", 0, messages
            try:
                # print("Querying GPT model...")
                # print(messages[-1]["content"])
                # for msg in messages:
                #     print(f"{msg['role']}: {msg['content']}\n")
                # client = OpenAI(api_key=openai.api_key)
                # response = client.chat.completions.create(
                #     model=self.model, messages=messages, temperature=temperature
                # )
                response = litellm.completion(
                    model=self.model, messages=messages, temperature=temperature
                )
                cost = float(litellm.completion_cost(completion_response=response) or 0.0)

                time.sleep(1)
                #print("Got response from GPT model:", response.choices[0].message.content)

                get_response = True

            except Exception as e:
                retry_count += 1
                rprint("[red][OPENAI ERROR][/red]:", e)
                time.sleep(1)

        rs = response.choices[0].message.content or ""
        #rs = self.parse_response(response)
        return rs, cost, messages

    def parse_response(self, response):
        return response.choices[0].message.content

    def reset(self):
        self.dialog_history_list = []


def if_two_sentence_similar_meaning(key, proxy, sentence1, sentence2):
    if sentence1 == "":
        sentence1 = " "
    if sentence2 == "":
        sentence2 = " "
    get_response = False
    while not get_response:
        try:
            response = litellm.embedding(
                model=EMBEDDING_MODEL, input=[sentence1, sentence2]
            )
            get_response = True
        except Exception as e:
            rprint("[red][OPENAI ERROR][/red]:", e)
            time.sleep(1)
    embedding_1 = response.data[0]["embedding"]
    embedding_2 = response.data[1]["embedding"]
    score = 1 - spatial.distance.cosine(embedding_1, embedding_2)
    if score > 0.9:
        return True
    else:
        return False
