import re

from llm.CallLLM import GPT, Claude, Gemini, Ollama

class LLMFactory:
    @staticmethod
    def get_llm(model_name: str):
        if model_name.lower() == "gpt":
            return GPT()
        elif model_name.lower() == "claude":
            return Claude()
        elif model_name.lower() == "gemini":
            return Gemini()
        elif model_name.startswith("ollama:"):
            actual_model = re.sub(r"^ollama:", "", model_name)  # Remove the `ollama:` prefix
            return Ollama(model_name=actual_model)
        else:
            raise ValueError(f"Unsupported LLM model: {model_name}")
