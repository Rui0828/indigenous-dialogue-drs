import os
import re
import json
import time
import logging
import requests
from abc import ABC, abstractmethod
from typing import Union

import configparser
import google.generativeai as genai
from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI

from llm.cost_tracker import add_cost
from response.utils import parse_json_response

config = configparser.ConfigParser()
config.read("config/config.ini", encoding="utf-8")
# gpt config
gpt_model = config.get("gpt", "model", fallback="gpt-4o")
gpt_max_tokens = config.getint("gpt", "max_tokens", fallback=512)
gpt_temperature = config.getfloat("gpt", "temperature", fallback=0)
gpt_overload_sleep = config.getint("gpt", "overload_sleep", fallback=3)
gpt_overload_retries = config.getint("gpt", "overload_retries", fallback=5)
# claude config
claude_model = config.get("claude", "model", fallback="claude-3-5-sonnet-20241022")
claude_max_tokens = config.getint("claude", "max_tokens", fallback=1000)
claude_temperature = config.getfloat("claude", "temperature", fallback=0)
claude_overload_sleep = config.getint("claude", "overload_sleep", fallback=3)
claude_overload_retries = config.getint("claude", "overload_retries", fallback=5)
# gemini config
gemini_model = config.get("gemini", "model", fallback="gemini-2.0-flash")
gemini_max_tokens = config.getint("gemini", "max_tokens", fallback=512)
gemini_temperature = config.getfloat("gemini", "temperature", fallback=0)
gemini_overload_sleep = config.getint("gemini", "overload_sleep", fallback=3)
gemini_overload_retries = config.getint("gemini", "overload_retries", fallback=5)
# ollama config
ollama_max_tokens = config.getint("ollama", "max_tokens", fallback=512)
ollama_temperature = config.getfloat("ollama", "temperature", fallback=0)

class LLMBase(ABC):
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = self._initialize_client()

    @abstractmethod
    def _initialize_client(self):
        """Initialize the LLM client"""
        pass

    @abstractmethod
    def get_response(self, prompt: Union[str, list[dict[str, str]]], json_mode: bool = False) -> Union[str, dict]:
        """Get the LLM response"""
        pass

    @abstractmethod
    def calculate_cost(self, response) -> dict[str, float]:
        """Calculate the API call cost"""
        pass

class GPT(LLMBase):
    def __init__(self):
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        super().__init__(api_key)

        self.model = gpt_model
        self.max_tokens = gpt_max_tokens
        self.temperature = gpt_temperature
        self.overload_sleep = gpt_overload_sleep
        self.overload_retries = gpt_overload_retries
        
        # GPT-4o pricing (USD per 1M tokens)
        self.input_rate = 2.50
        self.output_rate = 10.00
        self.cached_input_rate = 1.25
        
    def _initialize_client(self):
        return OpenAI(api_key=self.api_key)
    
    def calculate_cost(self, response) -> dict[str, float]:
        """Calculate the GPT API call cost"""
        # Get token usage
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        cached_tokens = response.usage.prompt_tokens_details.cached_tokens

        # Calculate each cost component
        input_cost = (input_tokens - cached_tokens) * (self.input_rate / 1_000_000)
        cached_cost = cached_tokens * (self.cached_input_rate / 1_000_000)
        output_cost = output_tokens * (self.output_rate / 1_000_000)
        total_cost = input_cost + cached_cost + output_cost
        
        return {
            'input_cost': round(input_cost, 6),
            'cached_cost': round(cached_cost, 6),
            'output_cost': round(output_cost, 6),
            'total_cost': round(total_cost, 6)
        }

    def get_response(self, prompt: Union[str, list[dict[str, str]]], json_mode: bool = False) -> dict:
        retry_count = 0  # current retry count
        
        while retry_count < self.overload_retries:
            try:
                request_params = {
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "messages": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
                }

                if json_mode:
                    request_params["response_format"] = {"type": "json_object"}

                response = self.client.chat.completions.create(**request_params)
                # Calculate and log costs
                costs = self.calculate_cost(response)
                logging.info(costs)
                add_cost(costs['total_cost'])
                
                result = response.choices[0].message.content
                return json.loads(result) if json_mode else parse_json_response(result)
            except Exception as e:
                if "Overloaded" in str(e):
                    retry_count += 1
                    logging.warning(f"GPT API Overloaded, retrying... ({retry_count}/{self.overload_retries})")
                    time.sleep(self.overload_sleep)
                else:
                    raise RuntimeError(f"GPT API Error: {str(e)}")
        
        # If the maximum number of retries is reached and it still fails, raise an error
        raise RuntimeError(f"GPT API Error: Overloaded after {self.overload_retries} retries.")

class Claude(LLMBase):
    def __init__(self):
        load_dotenv()
        api_key = os.getenv("ANTHROPIC_API_KEY")
        super().__init__(api_key)
        
        self.model = claude_model
        self.max_tokens = claude_max_tokens
        self.temperature = claude_temperature
        self.overload_sleep = claude_overload_sleep
        self.overload_retries = claude_overload_retries
        
        # Claude 3.5 Sonnet pricing (USD per 1M tokens)
        self.input_rate = 3.00
        self.output_rate = 15.00
        self.cache_write_rate = 3.75
        self.cache_read_rate = 0.30

    def _initialize_client(self):
        return Anthropic(api_key=self.api_key)

    def calculate_cost(self, response) -> dict[str, float]:
        """Calculate the Claude API call cost"""
        # Get token usage
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        cache_write_tokens = response.usage.cache_creation_input_tokens
        cache_read_tokens = response.usage.cache_read_input_tokens

        # Calculate each cost component
        regular_input_cost = (input_tokens - cache_write_tokens - 
                            cache_read_tokens) * (self.input_rate / 1_000_000)
        cache_write_cost = cache_write_tokens * (self.cache_write_rate / 1_000_000)
        cache_read_cost = cache_read_tokens * (self.cache_read_rate / 1_000_000)
        output_cost = output_tokens * (self.output_rate / 1_000_000)
        
        total_cost = (regular_input_cost + cache_write_cost + cache_read_cost + output_cost)
        
        return {
            'input_cost': round(regular_input_cost, 6),
            'cache_write_cost': round(cache_write_cost, 6),
            'cache_read_cost': round(cache_read_cost, 6),
            'output_cost': round(output_cost, 6),
            'total_cost': round(total_cost, 6)
        }

    def get_response(self, prompt: Union[str, list[dict[str, str]]], json_mode: bool = False) -> dict:
        retry_count = 0  # current retry count
        
        while retry_count < self.overload_retries:
            try:
                request_params = {
                    "model": self.model,
                    "max_tokens": self.max_tokens,  # required parameter
                    "temperature": self.temperature,
                    "messages": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
                }
                
                response = self.client.messages.create(**request_params)
                
                costs = self.calculate_cost(response)
                logging.info(costs)
                add_cost(costs['total_cost'])
                
                result = response.content[0].text
                return parse_json_response(result)
            except Exception as e:
                if "Overloaded" in str(e):
                    retry_count += 1
                    logging.warning(f"Claude API Overloaded, retrying... ({retry_count}/{self.overload_retries})")
                    time.sleep(self.overload_sleep) # wait for a while before retrying
                else:
                    raise RuntimeError(f"Claude API Error: {str(e)}")
        
        # If the maximum number of retries is reached and it still fails, raise an error
        raise RuntimeError(f"Claude API Error: Overloaded after {self.overload_retries} retries.")
    
class Gemini(LLMBase):
    def __init__(self):
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
        
        self.model = gemini_model
        self.max_tokens = gemini_max_tokens
        self.temperature = gemini_temperature
        self.overload_sleep = gemini_overload_sleep
        self.overload_retries = gemini_overload_retries
        
        super().__init__(api_key) # initialization requires api_key and model to be set first
        
    def _initialize_client(self):
        genai.configure(api_key=self.api_key)
        return genai.GenerativeModel(self.model)
    
    def calculate_cost(self, response) -> dict[str, float]:
        """Gemini has no API cost, return 0"""
        return {}
    
    def get_response(self, prompt: Union[str, list[dict[str, str]]], json_mode: bool = False) -> dict:
        retry_count = 0
        
        while retry_count < self.overload_retries:
            try:
                generation_config = {
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens
                }
                response = self.client.generate_content(prompt, generation_config=generation_config)
                result = response.text
                return parse_json_response(result)
            except Exception as e:
                if "Overloaded" in str(e):
                    retry_count += 1
                    logging.warning(f"Gemini API Overloaded, retrying... ({retry_count}/{self.overload_retries})")
                    time.sleep(self.overload_sleep)
                else:
                    raise RuntimeError(f"Gemini API Error: {str(e)}")
                
        raise RuntimeError(f"Gemini API Error: Overloaded after {self.overload_retries} retries.")

class Ollama(LLMBase):
    def __init__(self, model_name):
        super().__init__(api_key=None)
        load_dotenv()
        base_url = os.getenv("OLLAMA_URL")
        self.base_url = base_url
        self.model_name = model_name
        self.max_tokens = ollama_max_tokens
        self.temperature = ollama_temperature
        
    def _initialize_client(self):
        return None
    
    def calculate_cost(self, response) -> dict[str, float]:
        """Ollama runs locally, no API cost, return 0"""
        return {}
    
    def get_response(self, prompt: Union[str, list[dict[str, str]]], json_mode: bool = False) -> dict:        
        try:
            request_params = {
                "model": self.model_name,
                "messages": prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}],
                "stream": False,
                "options":{
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature
                }
            }
            payload = json.dumps(request_params)
            
            headers = {
                "Content-Type": "application/json",
                "accept": "application/json"
            }
            
            response = requests.post(self.base_url, headers=headers, data=payload)
            
            result = response.json()['message']['content']
            logging.info(f"LLM response: {result}")
            
            try: # experiment0310
                result_json = parse_json_response(result)
                return result_json
            except Exception as e:
                return {"selected_response": result, "translation": "解析失敗"}
        except Exception as e:
            raise RuntimeError(f"Ollama API Error: {str(e)}")

if __name__ == "__main__":
    import argparse

    ALL_MODELS = ["gpt", "claude", "gemini", "ollama"]
    parser = argparse.ArgumentParser(description="Smoke-test the LLM wrappers.")
    parser.add_argument(
        "-m", "--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS,
        help="Which LLM(s) to test. Default: all.",
    )
    parser.add_argument(
        "--ollama-model", default="llama3.3:latest",
        help="Model name for the Ollama test (default: llama3.3:latest).",
    )
    args = parser.parse_args()

    prompt = """Who are you? Please answer in JSON format.
```json
{
    "response": your_response
}
```"""

    def build(name):
        if name == "gpt":
            return GPT()
        if name == "claude":
            return Claude()
        if name == "gemini":
            return Gemini()
        if name == "ollama":
            return Ollama(args.ollama_model)

    for name in args.models:
        try:
            response = build(name).get_response(prompt)
            print(f"{name} response:")
            print(response)
        except Exception as e:
            print(f"{name} test error: {str(e)}")
        print("-" * 40)