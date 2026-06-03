import re
import json
import argparse
import configparser
from translation.indig2ch.sdx_retrieve import IndigRetrieval
from llm.CallLLM import GPT, Claude

class IndigToChineseTranslator:
    # def __init__(self, sentences_path, lexicon_path, retrieve_sentence_num, llm_type, prompt_path, fuzzratio_threshold, word_in_phrases_limit):
    def __init__(self, indig_lang, base_path, tribe_code2en_path, retrieve_sentence_num, llm_type, prompt_path, fuzzratio_threshold, word_in_phrases_limit):
        
        sentences_path = f"{base_path}/{indig_lang}_sentences.json"
        lexicon_path = f"{base_path}/{indig_lang}_lexicon.json"
        
        self.retriever = IndigRetrieval(sentences_path, lexicon_path, retrieve_sentence_num, fuzzratio_threshold, word_in_phrases_limit)
        if llm_type == "gpt":
            self.llm = GPT()
        elif llm_type == "claude":
            self.llm = Claude()
        else:
            raise ValueError(f"Unsupported LLM type: {llm_type}")
        self.prompt_path = prompt_path
        
        with open(sentences_path, "r", encoding="utf-8") as f:
            self.all_indig2ch = json.load(f)
        
        with open(tribe_code2en_path, "r", encoding="utf-8") as f:
            self.indig_lang_name = json.load(f)[indig_lang]
        
    def _get_prompt(self, input_sentence: str, examples: str) -> str:
        try:
            with open(self.prompt_path, 'r', encoding='utf-8') as file:
                prompt_content = file.read()
            return prompt_content.format(indig_lang_name=self.indig_lang_name, input_sentence=input_sentence, examples=examples)
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file {self.prompt_path} not found, please check whether the file exists.")

    def translate(self, input_sentence):
        
        if input_sentence in self.all_indig2ch:
            return self.all_indig2ch[input_sentence], "N/A"
        
        examples, rtr_score = self.retriever.retrieve_examples(input_sentence)
        
        # print("Examples:", examples)
        
        input_sentence = input_sentence + '.' if re.search(r'[a-zA-Z0-9]$', input_sentence) else input_sentence
        prompt = self._get_prompt(input_sentence, examples)
        
        # print("Prompt:", prompt)
        
        response = self.llm.get_response(prompt, json_mode=True)
        translation = response['translation']
        
        return translation, rtr_score


def load_config(config_path="config/config.ini"):
    """Load configuration from the ini file."""
    config = configparser.ConfigParser()
    config.read(config_path, encoding="utf-8")
    return {
        "retrieve_sentence_num": config.getint("translation.indig2ch", "retrieve_sentence_num", fallback=5),
        "fuzzratio_threshold": config.getint("translation.indig2ch", "fuzzratio_threshold", fallback=3),
        "word_in_phrases_limit": config.getint("translation.indig2ch", "word_in_phrases_limit", fallback=3),
        "llm_type": config.get("translation.indig2ch", "llm_type", fallback="gpt"),
        # "sentences_path": config['translation.datapath']['sentences'],
        # "lexicon_path": config['translation.datapath']['lexicon'],
        "prompt_path": config['translation.indig2ch']['prompt_path'],
        "translation_base_path": config['translation.datapath']['base_path'],
        "default_indig_lang": config.get("default", "indig_lang", fallback="CAA"),
        "tribe_code2en_path": config['tribePath']['tribe_code2en']
    }

def parse_arguments(defaults):
    """Parse command-line arguments, overriding config defaults."""
    parser = argparse.ArgumentParser(description="Indig-to-Chinese translations.")
    parser.add_argument("input_sentence", type=str, help="Input sentence to process.")
    parser.add_argument("--retrieve_sentence_num", type=int, default=defaults["retrieve_sentence_num"], help="Number of sentences to retrieve.")
    # parser.add_argument("--sentences_path", type=str, default=defaults["sentences_path"], help="Path to the sentences file.")
    # parser.add_argument("--lexicon_path", type=str, default=defaults["lexicon_path"], help="Path to the lexicon file.")
    parser.add_argument("--llm_type", type=str, default=defaults["llm_type"], help="Type of LLM model to use.")
    parser.add_argument("--prompt_path", type=str, default=defaults["prompt_path"], help="Path to the prompt file.")
    parser.add_argument("--fuzzratio_threshold", type=int, default=defaults["fuzzratio_threshold"], help="Levenshtein distance threshold.")
    parser.add_argument("--word_in_phrases_limit", type=int, default=defaults["word_in_phrases_limit"], help="Limit of words in phrases.")
    parser.add_argument("--base_path", type=str, default=defaults["translation_base_path"], help="Base path for the translation files.")
    parser.add_argument("--indig_lang", type=str, default=defaults["default_indig_lang"], help="Default indigenous language.")
    parser.add_argument("--tribe_code2en_path", type=str, default=defaults["tribe_code2en_path"], help="Path to the tribe code to English name file.")
    return parser.parse_args()

if __name__ == "__main__":
    # Load defaults from config
    config_defaults = load_config()

    # Parse arguments with overrides
    args = parse_arguments(config_defaults)

    # Extract parameters
    input_sentence = args.input_sentence
    retrieve_sentence_num = args.retrieve_sentence_num
    # sentences_path = args.sentences_path
    # lexicon_path = args.lexicon_path
    llm_type = args.llm_type
    prompt_path = args.prompt_path
    fuzzratio_threshold = args.fuzzratio_threshold
    word_in_phrases_limit = args.word_in_phrases_limit
    base_path = args.base_path
    indig_lang = args.indig_lang
    tribe_code2en_path = args.tribe_code2en_path
    
    # Initialize the translator
    translator = IndigToChineseTranslator(indig_lang, base_path, tribe_code2en_path, retrieve_sentence_num, llm_type, prompt_path, fuzzratio_threshold, word_in_phrases_limit)

    # Translate the input sentence
    translation, rtr_score = translator.translate(input_sentence)

    # Output results
    print("[Test the translation function]")
    print("LLM model:", llm_type)
    print("Input sentence:", input_sentence)
    print("Translation:", translation)
    print("rtr_score:", rtr_score)
    print("Test completed!")


# Example usage:
#   python -m translation.indig2ch.translation "<indigenous-language sentence>" --indig_lang CAA