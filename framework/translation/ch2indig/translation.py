import json
import argparse
import configparser
from translation.ch2indig.knn import KNNRetriever
from llm.CallLLM import GPT, Claude
import warnings
import logging


# Ignore all FutureWarnings
warnings.filterwarnings("ignore", category=FutureWarning)


assistant_response_format = """```json
{{
    "translation": "{}"
}}
```"""


class Ch2IndigTranslator:
    def __init__(self, indig_lang, base_path, tribe_code2en_path, knn_k, cot_num, findlexicon, emb_model, llm_type, prompt_path):
        
        
        sentences_path = f"{base_path}/{indig_lang}_sentences.json"
        lexicon_path = f"{base_path}/{indig_lang}_lexicon.json"
        sentence_embedding_path = f"{base_path}/{indig_lang}_sentence_embeddings.npy"
        lexicon_embedding_path = f"{base_path}/{indig_lang}_lexicon_embeddings.npy"
        
        self.knn = KNNRetriever(sentences_path, lexicon_path, sentence_embedding_path, lexicon_embedding_path, emb_model)
        self.knn_k = knn_k
        self.cot_num = cot_num
        self.findlexicon = findlexicon
        
        if llm_type == "gpt":
            self.llm = GPT()
        elif llm_type == "claude":
            self.llm = Claude()
        else:
            raise ValueError(f"Unsupported LLM type: {llm_type}")
        
        self.prompt_path = prompt_path
        self.all_ch2indig = {value: key for key, value in json.load(open(sentences_path, "r", encoding="utf-8")).items()}

        with open(tribe_code2en_path, "r", encoding="utf-8") as f:
                self.indig_lang_name = json.load(f)[indig_lang]
    
    def _get_prompt(self, input_sentence: str, examples: str) -> str:
        try:
            with open(self.prompt_path, 'r', encoding='utf-8') as file:
                prompt_content = file.read()
            return prompt_content.format(indig_lang_name=self.indig_lang_name, input_sentence=input_sentence, examples=examples)
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file {self.prompt_path} not found, please check whether the file exists.")


    # Translation function
    def translate(self, sentence):
        
        if sentence in self.all_ch2indig:
            return self.all_ch2indig[sentence]
        
        # Get knn examples
        examples = self.knn.find_knn_examples(sentence, self.knn_k, self.findlexicon)
        cot_examples = self.knn.find_knn_examples_topN_sentence(sentence, self.cot_num)

        # Generate messages
        messages = []
        for i in cot_examples:
            # COT examples
            cot_examples_content = self.knn.find_knn_examples(i[0], self.knn_k, self.findlexicon)
            cot_prompt_content = self._get_prompt(i[0], cot_examples_content)
            
            messages.append({"role": "user", "content": cot_prompt_content})
            messages.append({"role": "assistant","content": assistant_response_format.format(i[1])})

        # Target sentence
        target_prompt_content = self._get_prompt(sentence, examples)
        messages.append({"role": "user", "content": target_prompt_content})
        
        # print(messages)
        
        # Generate translation
        response = self.llm.get_response(messages, json_mode=True)
        translation = response['translation']
        
        return translation


def load_config(config_path="config/config.ini"):
    """Load configuration from the ini file."""
    config = configparser.ConfigParser()
    config.read(config_path, encoding="utf-8")
    return {
        "Knn_k": config.getint("translation.ch2indig", "Knn_k", fallback=5),
        "COT_num": config.getint("translation.ch2indig", "COT_num", fallback=5),
        "findlexicon": config.get("translation.ch2indig", "Find_lexicon", fallback=True),
        "llm_type": config.get("translation.ch2indig", "llm_type", fallback="gpt"),
        "emb_model":config.get("translation.ch2indig", "embedding_model", fallback="DMetaSoul/sbert-chinese-general-v2"),
        # "sentences_path": config['translation.datapath']['sentences'],
        # "lexicon_path": config['translation.datapath']['lexicon'],
        # "sentence_embedding_path": config['translation.datapath']['sentence_embedding'],
        # "lexicon_embedding_path": config['translation.datapath']['lexicon_embedding'],
        "prompt_path": config['translation.ch2indig']['prompt_path'],
        "translation_base_path": config['translation.datapath']['base_path'],
        "default_indig_lang": config.get("default", "indig_lang", fallback="CAA"),
        "tribe_code2en_path": config['tribePath']['tribe_code2en']
    }

def parse_arguments(defaults):
    """Parse command-line arguments, overriding config defaults."""
    parser = argparse.ArgumentParser(description="Chinese-to-Indig translations.")
    parser.add_argument("input_sentence", type=str, help="Input sentence to process.")
    parser.add_argument("--Knn_k", type=int, default=defaults["Knn_k"], help="Number of nearest neighbors to retrieve.")
    parser.add_argument("--findlexicon", type=bool, default=defaults["findlexicon"], help="Whether to find lexicon.")
    parser.add_argument("--COT_num", type=int, default=defaults["COT_num"], help="Number of COT examples to retrieve.")
    # parser.add_argument("--sentences_path", type=str, default=defaults["sentences_path"], help="Path to the sentences file.")
    # parser.add_argument("--lexicon_path", type=str, default=defaults["lexicon_path"], help="Path to the lexicon file.")
    # parser.add_argument("--sentence_embedding_path", type=str, default=defaults["sentence_embedding_path"], help="Path to the sentence embedding file.")
    # parser.add_argument("--lexicon_embedding_path", type=str, default=defaults["lexicon_embedding_path"], help="Path to the lexicon embedding file.")
    parser.add_argument("--emb_model", type=str, default=defaults["emb_model"], help="Type of embedding model to use.")
    parser.add_argument("--llm_type", type=str, default=defaults["llm_type"], help="Type of LLM model to use.")
    parser.add_argument("--prompt_path", type=str, default=defaults["prompt_path"], help="Path to the prompt file.")
    parser.add_argument("--base_path", type=str, default=defaults["translation_base_path"], help="Base path for the translation files.")
    parser.add_argument("--indig_lang", type=str, default=defaults["default_indig_lang"], help="Default indigenous language.")
    parser.add_argument("--tribe_code2en_path", type=str, default=defaults["tribe_code2en_path"], help="Path to the tribe code to English name file.")
    
    return parser.parse_args()


# Test
if __name__ == "__main__":
    
    # Ignore all FutureWarnings
    warnings.filterwarnings("ignore", category=FutureWarning)

    # Set up logging to reduce output from the transformers module
    logging.getLogger("transformers").setLevel(logging.ERROR)

    # Load defaults from config
    config_defaults = load_config()
    
    # Parse arguments with overrides
    args = parse_arguments(config_defaults)
    
    # Extract parameters
    sentence = args.input_sentence
    knn_k = args.Knn_k
    cot_num = args.COT_num
    findlexicon = args.findlexicon
    # sentences_path = args.sentences_path
    # lexicon_path = args.lexicon_path
    # sentence_embedding_path = args.sentence_embedding_path
    # lexicon_embedding_path = args.lexicon_embedding_path
    emb_model = args.emb_model
    llm_type = args.llm_type
    prompt_path = args.prompt_path
    base_path = args.base_path
    indig_lang = args.indig_lang
    tribe_code2en_path = args.tribe_code2en_path
    
    # Initialize the translator
    translator = Ch2IndigTranslator(indig_lang, base_path, tribe_code2en_path, knn_k, cot_num, findlexicon, emb_model, llm_type, prompt_path)
    
    print("Test the translation function")
    print("LLM model:", llm_type)
    print("Input sentence:", sentence)
    result  = translator.translate(sentence)
    print("Translate:", result)
    print("Test completed")


# Example usage (ch2indig takes a Chinese sentence as input):
#   python -m translation.ch2indig.translation "我們工作很勤勞。" --indig_lang CAA