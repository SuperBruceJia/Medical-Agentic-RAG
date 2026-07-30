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

import re
import json
import asyncio

from openai import AsyncOpenAI

from lib.prompts import (
    system_prompt,
    direct_prompt,
    direct_evidence_prompt,
    unstructured_evidence_prompt,
    tool_prompt,
    tool_evidence_prompt,
    document_prompt_template,
    document_revise_template,
)
from lib.tools import (
    generate_options,
    perform_comparison,
    enable_search,
    relevance_analysis,
    locate_evidence,
)


class Agent:
    # Initialization method for OpenAgent class, where parameters like model settings and API keys are passed
    def __init__(
            self,
            model_id=None,
            temperature=0.0,
            top_p=1,
            max_tokens=8192,
            api_key=None,
            api_base=None,
            num_gpus_vllm=None,
            gpu_utilization_vllm=None,
            max_model_len_vllm=None,
    ):
        self.model_id = model_id
        self.temperature = temperature
        self.top_p = top_p
        self.initial_temperature = temperature  # Used after run_with_retries
        self.initial_top_p = top_p  # Used after run_with_retries
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.api_base = api_base
        self.num_gpus_vllm = num_gpus_vllm
        self.gpu_utilization_vllm = gpu_utilization_vllm
        self.max_model_len_vllm = max_model_len_vllm

    def run_main_loop(self, mode, background, option, option_range, document, top_doc_batch_size):
        # Main loop to handle different modes of operation for the agent
        self.background = background
        self.option = option
        self.option_range = option_range
        self.document = document
        self.top_doc_batch_size = top_doc_batch_size

        # Create an asynchronous OpenAI client
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
            timeout=1200,
            max_retries=100
        )

        # Determine which type of prompt to run based on the mode
        if mode == "direct_prompt":
            prediction, response = self.run_direct_prompt_retries(max_retries=10)
        elif mode == "direct_prompt_with_evidence":
            prediction, response = self.run_direct_prompt_with_evidence_retries(max_retries=10)
        elif mode == "unstructured_prompt_with_evidence":
            prediction, response = self.run_unstructured_prompt_with_evidence_retries(max_retries=10)
        elif mode == "tool_using_close_book":
            # For Open-ended QA setting
            # available_tools = [
            #     generate_options,
            # ]
            # For Multiple-choice QA setting
            available_tools = [
                generate_options,
            ]
            prediction, response = self.run_with_evidence_retries(available_tools, max_retries=10)
        else:  # tool_using_open_book
            # For Open-ended QA setting
            # available_tools = [
            #     generate_options,
            #     perform_comparison,
            #     enable_search,
            #     relevance_analysis,
            #     locate_evidence,
            # ]
            # For Multiple-choice QA setting
            available_tools = [
                perform_comparison,
                enable_search,
                relevance_analysis,
                locate_evidence,
            ]
            prediction, response = self.run_with_evidence_retries(available_tools, max_retries=10)

        return str(prediction), response

    def run_with_retries(self, method, *args, max_retries=3, **kwargs):
        """
        Generic retry function for running different agent prompts.

        :param method: The method to execute.
        :param args: Positional arguments for the method.
        :param max_retries: Maximum number of retries before returning.
        :param kwargs: Keyword arguments for the method.
        :return: Tuple (final_response, response)
        """
        consecutive_none_count = 0  # Counter for consecutive None responses
        while consecutive_none_count < max_retries:
            prediction, response = method(*args, **kwargs)

            # If the prediction is None, retry
            if prediction is None:
                consecutive_none_count += 1
                # Set a new temperature and top_p
                self.temperature = 0.7
                self.top_p = 0.8
                print("Trying again with consecutive_none_count: ", consecutive_none_count)
            else:
                return prediction, response  # Return valid response

        # Restore the default temperature and top_p
        self.temperature = self.initial_temperature
        self.top_p = self.initial_top_p

        return prediction, response  # Return after max retries

    def run_direct_prompt_retries(self, max_retries=3):
        # Retry logic for running the direct prompt
        return self.run_with_retries(self.run_agent_direct_prompt, max_retries=max_retries)

    def run_direct_prompt_with_evidence_retries(self, max_retries=3):
        # Retry logic for running the direct prompt with evidence
        return self.run_with_retries(self.run_agent_direct_prompt_with_evidence, max_retries=max_retries)

    def run_unstructured_prompt_with_evidence_retries(self, max_retries=3):
        # Retry logic for running the unstructured prompt with evidence
        return self.run_with_retries(self.run_agent_unstructured_prompt_with_evidence, max_retries=max_retries)

    def run_with_evidence_retries(self, available_tools, max_retries=3):
        # Retry logic for running a prompt with evidence tools
        return self.run_with_retries(self.run_agent_with_tool_with_evidence, available_tools, max_retries=max_retries)

    async def get_response(self, message, tools=None):
        """
        Asynchronous function to send a message to OpenAI's API and get a response.
        This function handles both normal and tool-based completions.
        """
        try:
            if tools:
                # Send message with tools
                response = await self.client.chat.completions.create(
                    model=self.model_id,
                    messages=message,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                    tools=tools
                )
            else:
                # Send normal message without tools
                response = await self.client.chat.completions.create(
                    model=self.model_id,
                    messages=message,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                )
            return response
        except Exception as e:
            # If there's an error, return a timeout message
            response = "There is a Timeout issue for getting the response! Please try again!"
            print(f"Request failed: {e}")
            return response

    def run_agent(self, prompt):
        """
        This function is responsible for handling the agent's response based on the given prompt.
        It sends the prompt to the API and processes the response.
        """
        messages = [
            {"role": "system", "content": system_prompt},  # System prompt
            {"role": "user", "content": prompt}  # User's initial query
        ]

        # Run the async function
        response = asyncio.run(self.get_response(messages))
        if response == "There is a Timeout issue for getting the response! Please try again!":
            pass  # Ignore the timeout message
        else:
            response = response.choices[0].message.model_dump()

        # Extract result from response
        result = re.search(r"<final_result>(.*)</final_result>", str(response), re.DOTALL)
        if result is not None:
            result = str(result.group(1))

        return result, response

    def run_agent_with_tool(self, prompt, tools):
        messages = [
            {"role": "system", "content": system_prompt},  # System prompt
            {"role": "user", "content": prompt}  # User's initial query
        ]
        full_messages = [
            {"role": "system", "content": system_prompt},  # System prompt
            {"role": "user", "content": prompt}  # User's initial query
        ]

        # Run the async function
        full_response = asyncio.run(self.get_response(messages, tools))
        if full_response == "There is a Timeout issue for getting the response! Please try again!":
            response = {"role": "user", "content": full_response}
        else:
            response = full_response.choices[0].message.model_dump()
        messages.append(response)
        full_messages.append(response)
        print('AI agent response:\n', response, '\n\n')

        memory = []
        while full_response.choices[0].finish_reason == "tool_calls":
            tool_response, fn_names, fn_args = self.get_reply_for_tool(response)
            for item, name, args in zip(tool_response, fn_names, fn_args):
                if item is not None:
                    messages.append(item)
                    full_messages.append(item)

                if name == "locate_evidence":
                    pattern = re.compile(r'<quote>(.*?)</quote>')
                    cache = pattern.findall(args['evidence'])

                    if len(cache) > 0:
                        doc = next((item["content"] for item in messages if item.get("role") == "tool"), None)
                        if doc is not None:
                            for raw_id in cache:
                                # Clean up the ID: remove "ID: ", "ID:", or "ID"
                                cleaned_id = raw_id.replace("ID: ", "").replace("ID:", "").replace("ID", "").strip()

                                # Match using cleaned ID
                                pattern = (
                                    fr"ID:\s*{re.escape(cleaned_id)},\s*Content:\s*"
                                    fr"(.*?)(?:\.\"|\.')(?=\s*(?:,|\]|$))"
                                )
                                match = re.search(pattern, doc, re.DOTALL)
                                if match:
                                    memory.append(match.group(1).strip() + ".")
                                else:
                                    if len(cleaned_id) > 1 and cleaned_id != " ":
                                        print("Didn't find ID:", cleaned_id)

                    if self.document is not None and len(self.document) != 0:
                        tool_call_id = next(
                            (item["tool_call_id"] for item in messages if item.get("role") == "tool"),
                            None
                        )
                        messages = [item for item in messages if item.get("role") != "tool"]
                        messages.append({
                            "role": "tool",
                            "content": str(document_prompt_template.format(
                                document=self.document[:self.top_doc_batch_size])
                            ),
                            "tool_call_id": tool_call_id,
                        })
                        full_messages.append({
                            "role": "tool",
                            "content": str(document_prompt_template.format(
                                document=self.document[:self.top_doc_batch_size])
                            ),
                            "tool_call_id": tool_call_id,
                        })
                        self.document = self.document[self.top_doc_batch_size:]

            # Asynchronous API call inside the loop
            full_response = asyncio.run(self.get_response(messages, tools))
            if full_response == "There is a Timeout issue for getting the response! Please try again!":
                response = {"role": "user", "content": full_response}
            else:
                response = full_response.choices[0].message.model_dump()
            messages.append(response)
            full_messages.append(response)
            print('AI agent response:\n', response, '\n\n')

        if len(memory) > 0:
            messages.append({
                "role": "user",
                "content": str(document_revise_template.format(document="\n".join(memory))),
            })
            full_messages.append({
                "role": "user",
                "content": str(document_revise_template.format(document="\n".join(memory))),
            })

            full_response = asyncio.run(self.get_response(messages))
            if full_response == "There is a Timeout issue for getting the response! Please try again!":
                response = {"role": "user", "content": full_response}
            else:
                response = full_response.choices[0].message.model_dump()
            messages.append(response)
            full_messages.append(response)
            print('AI agent response:\n', response, "\n", '=' * 100, '\n\n')

        result = re.search(r"<final_result>(.*)</final_result>", str(response), re.DOTALL)
        if result is not None:
            result = str(result.group(1))

        return result, full_messages

    def run_agent_direct_prompt(self):
        # Direct prompt
        prompt = direct_prompt.format(
            background=self.background,
        )
        answer, response = self.run_agent(prompt=prompt)
        print('Direct prompt without evidence:\n', response, '\n\n')
        return answer, response

    def run_agent_direct_prompt_with_evidence(self):
        # Direct prompt with evidence
        prompt = direct_evidence_prompt.format(
            background=self.background,
            document=self.document
        )
        answer, response = self.run_agent(prompt=prompt)
        print('Direct prompt with evidence:\n', response, '\n\n')
        return answer, response

    def run_agent_unstructured_prompt_with_evidence(self):
        # Unstructured prompt with evidence
        prompt = unstructured_evidence_prompt.format(
            background=self.background,
            document=self.document
        )
        answer, response = self.run_agent(prompt=prompt)
        print('Unstructured prompt with evidence:\n', response, '\n\n')
        return answer, response

    def run_agent_with_tool_with_evidence(self, tools):
        if len(tools) > 1:
            # For Open-ended QA setting
            prompt = tool_evidence_prompt.format(
                background=self.background,
            )
            # For Multiple-choice QA setting
            # Tool using prompt with evidence (open-book Settings)
            prompt = tool_evidence_prompt.format(
                background=self.background,
                option=self.option
            )
        else:
            # Tool using prompt with evidence (close-book Settings)
            # For Open-ended QA setting
            # prompt = tool_prompt.format(
            #     background=self.background,
            # )
            # For Multiple-choice QA setting
            prompt = tool_prompt.format(
                background=self.background,
                option=self.option
            )
        answer, response = self.run_agent_with_tool(prompt=prompt, tools=tools)
        return answer, response

    def get_reply_for_tool(self, message):
        content = []
        fn_names = []
        fn_args = []

        if tool_calls := message.get("tool_calls", None):
            for tool_call in tool_calls:
                call_id: str = tool_call["id"]
                if fn_call := tool_call.get("function"):
                    fn_name: str = fn_call["name"]
                    fn_arg: dict = json.loads(fn_call["arguments"])
                    fn_names.append(fn_name)
                    fn_args.append(fn_arg)

                    if fn_name == "enable_search":
                        if "yes" in str(fn_call["arguments"]).lower():
                            content.append({
                                "role": "tool",
                                "content": str(document_prompt_template.format(
                                    document=self.document[:self.top_doc_batch_size])
                                ),
                                "tool_call_id": call_id,
                            })
                            self.document = self.document[self.top_doc_batch_size:]
                        else:
                            res = (
                                "You didn't enable the search tool so no documents are returned. "
                                "Please try again if you need relevant documents for patients' diagnosis."
                            )
                            content.append({
                                "role": "tool",
                                "content": res,
                                "tool_call_id": call_id
                            })
                    else:
                        content.append(None)

        return content, fn_names, fn_args
