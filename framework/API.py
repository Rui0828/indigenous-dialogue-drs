import configparser
import io
import json
import logging
import os
import warnings
from contextlib import redirect_stdout
from datetime import datetime, timezone

import pytz
from fastapi import FastAPI

from llm.cost_tracker import get_cost, reset_cost
from response.responser import Responser
from translation.indig2ch.translation import IndigToChineseTranslator
from translation.ch2indig.translation import Ch2IndigTranslator

# Ignore all FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning)

def load_config(config_path="config/config.ini"):
    """Load configuration from the ini file."""
    config = configparser.ConfigParser()
    config.read(config_path, encoding="utf-8")
    return {
        # indig2ch
        "retrieve_sentence_num": config.getint("translation.indig2ch", "retrieve_sentence_num", fallback=5),
        "indig2ch_llm_type": config.get("translation.indig2ch", "llm_type", fallback="gpt"),
        "levenshtein_threshold": config.getint("translation.indig2ch", "levenshtein_threshold", fallback=3),
        "word_in_phrases_limit": config.getint("translation.indig2ch", "word_in_phrases_limit", fallback=3),
        "indig2ch_prompt_path": config['translation.indig2ch']['prompt_path'],
        
        # ch2indig
        "Knn_k": config.getint("translation.ch2indig", "Knn_k", fallback=5),
        "COT_num": config.getint("translation.ch2indig", "COT_num", fallback=5),
        "findlexicon": config.get("translation.ch2indig", "Find_lexicon", fallback=True),
        "ch2indig_llm_type": config.get("translation.ch2indig", "llm_type", fallback="gpt"),
        "emb_model":config.get("translation.ch2indig", "embedding_model", fallback="DMetaSoul/sbert-chinese-general-v2"),
        "ch2indig_prompt_path": config['translation.ch2indig']['prompt_path'],
        
        # Paths
        "translation_base_path": config['translation.datapath']['base_path'],
        # "sentences_path": config['translation.datapath']['sentences'],
        # "lexicon_path": config['translation.datapath']['lexicon'],
        "sentence_embedding_path": config['translation.datapath']['sentence_embedding'],
        "lexicon_embedding_path": config['translation.datapath']['lexicon_embedding'],
        
        # default indigenious language
        "default_indig_lang": config.defaults().get("indig_lang", "CAA"), # config.defaults() -> Dict[str, str]; dict does not support the fallback parameter
        "tribe_code2en_path": config['tribePath']['tribe_code2en']
    }

# Set timezone to UTC+8 (Asia/Taipei)
timezone = pytz.timezone("Asia/Taipei")
current_time = datetime.now(timezone)

# Create logs directory if it doesn't exist
if not os.path.exists("logs"):
    os.makedirs("logs")

# Delete log files that do not contain "-"
for file in os.listdir("logs"):
    # Construct the full file path
    file_path = os.path.join("logs", file)

    # Process only files (ignore directories)
    if os.path.isfile(file_path):
        try:
            # Read the file content
            with open(file_path, "r") as f:
                content = f.read()  
            # Check if "-" is not in the file content
            if "-" not in content:
                # Delete the file
                os.remove(file_path)
                print(f"Deleted file: {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")


# Configure logging
log_filename = current_time.strftime("logs/log_%Y-%m-%d_%H-%M-%S.log")
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(message)s"
)

# Load configuration  
config = load_config()

# Extract parameters
retrieve_sentence_num = config["retrieve_sentence_num"]
indig2ch_llm_type = config["indig2ch_llm_type"]
levenshtein_threshold = config["levenshtein_threshold"]
knn_k = config["Knn_k"]
cot_num = config["COT_num"]
findlexicon = config["findlexicon"]
# sentences_path = config["sentences_path"]
# lexicon_path = config["lexicon_path"]
# sentence_embedding_path = config["sentence_embedding_path"]
# lexicon_embedding_path = config["lexicon_embedding_path"]
emb_model = config["emb_model"]
ch2indig_llm_type = config["ch2indig_llm_type"]
word_in_phrases_limit = config["word_in_phrases_limit"]
indig2ch_prompt_path = config["indig2ch_prompt_path"]
ch2indig_prompt_path = config["ch2indig_prompt_path"]
default_indig_lang = config["default_indig_lang"]
translation_base_path = config["translation_base_path"]
tribe_code2en_path = config["tribe_code2en_path"]


# Configure logging to only allow manually recorded messages
logging.basicConfig(
    level=logging.CRITICAL,  # Set to CRITICAL to ignore logs of other levels
    format='%(asctime)s - %(message)s',
)

def capture_print(func, *args, **kwargs):
    """Capture the output of `print`, log it via logging, and return the function's result."""
    output_buffer = io.StringIO()
    with redirect_stdout(output_buffer):
        result = func(*args, **kwargs)
    captured_output = output_buffer.getvalue().strip()
    return result, captured_output


# Initialize
indig2ch_lang = default_indig_lang
ch2indig_lang = default_indig_lang

# Load tribe list
def check_files(code_list):
    supported = []

    for code in code_list:
        code = "CAA" if code == "CAA_old" else code # Preserve old corpus
        sentence_file = f"{translation_base_path}/{code}_sentences.json"
        lexicon_file = f"{translation_base_path}/{code}_lexicon.json"

        if os.path.exists(sentence_file) and os.path.exists(lexicon_file):
            supported.append(code)
        else:
            if not os.path.exists(sentence_file):
                print(f"Missing: {sentence_file}")
            if not os.path.exists(lexicon_file):
                print(f"Missing: {lexicon_file}")

    return supported

with open(tribe_code2en_path, "r", encoding="utf-8") as f:
    tribe2en = json.load(f)
    tribe_list = check_files(list(tribe2en.keys()))

# Initialize the translator
indig2ch, captured_output  = capture_print(IndigToChineseTranslator, indig2ch_lang, translation_base_path, tribe_code2en_path, retrieve_sentence_num, indig2ch_llm_type, indig2ch_prompt_path, levenshtein_threshold, word_in_phrases_limit)
logging.info(captured_output) if captured_output else None

ch2indig, captured_output = capture_print(Ch2IndigTranslator, indig2ch_lang, translation_base_path, tribe_code2en_path, knn_k, cot_num, findlexicon, emb_model, ch2indig_llm_type, ch2indig_prompt_path)
logging.info(captured_output) if captured_output else None


app = FastAPI()

@app.get("/")
def read_root():
    return {"default": "please enter the sentence after the address "}

@app.get("/ch2indig/{input_sentence}")
def read_user(
    input_sentence: str,
    indig_lang: str = default_indig_lang,
    llm: str = ch2indig_llm_type,
    ):
    global ch2indig_lang
    global ch2indig
    prn_info = "[TIME]: " + datetime.now(timezone).strftime("%Y-%m-%d %H:%M:%S") + "\n"
    prn_info += "[MODE]: ch2indig\n"
    
    if indig_lang not in tribe_list:
            return {"error": f"Unsupported indig_lang: {indig_lang}"}
    
    if indig_lang != ch2indig_lang:
        ch2indig_lang = indig_lang
        logging.info(f"[ch2indig] Switching to {ch2indig_lang}...")
        ch2indig, captured_output = capture_print(Ch2IndigTranslator, ch2indig_lang, translation_base_path, tribe_code2en_path, knn_k, cot_num, findlexicon, emb_model, ch2indig_llm_type, ch2indig_prompt_path)
        logging.info(captured_output) if captured_output else None
        logging.info("Switching completed.")
        logging.info("-"*100) 
    
    prn_info += "[IndigLang]: " + tribe2en[indig_lang] + "\n"
    prn_info += "[INPUT]: " + input_sentence + "\n"
    # result = ch2indig.translate(input_sentence)
    result, captured_output = capture_print(ch2indig.translate, input_sentence)
    prn_info += "[OUTPUT]: " + result + "\n"
    prn_info += captured_output if captured_output else ""
    prn_info += "-"*100
    logging.info(prn_info)
    total_cost = get_cost()
    reset_cost()
    return {"indig_lang":indig_lang, "indig": result, "cost": total_cost}

@app.get("/indig2ch/{input_sentence}")
def read_user(
    input_sentence: str, 
    indig_lang: str = default_indig_lang,
    llm: str = indig2ch_llm_type,
    ):
    global indig2ch_lang
    global indig2ch
    prn_info = "[TIME]: " + datetime.now(timezone).strftime("%Y-%m-%d %H:%M:%S") + "\n"
    prn_info += "[MODE]: indig2ch\n"
    
    if indig_lang not in tribe_list:
            return {"error": f"Unsupported indig_lang: {indig_lang}"}
        
    if indig_lang != indig2ch_lang:
        indig2ch_lang = indig_lang
        logging.info(f"[indig2ch] Switching to {indig2ch_lang}...")
        indig2ch, captured_output = capture_print(IndigToChineseTranslator, indig2ch_lang, translation_base_path,  tribe_code2en_path, retrieve_sentence_num, indig2ch_llm_type, indig2ch_prompt_path, levenshtein_threshold, word_in_phrases_limit)
        logging.info(captured_output) if captured_output else None
        logging.info("Switching completed.")
        logging.info("-"*100)
    
    prn_info += "[IndigLang]: " + tribe2en[indig_lang] + "\n"
    prn_info += "[INPUT]: " + input_sentence + "\n"
    # translation, rtr_score = indig2ch.translate(input_sentence)
    result, captured_output = capture_print(indig2ch.translate, input_sentence)
    translation, rtr_score = result
    prn_info += "[OUTPUT]: " + translation + "\n"
    prn_info += captured_output if captured_output else ""
    prn_info += "-"*100
    logging.info(prn_info)
    total_cost = get_cost()
    reset_cost()
    return {"indig_lang":indig_lang, "chinese": translation, "rtr_score": rtr_score, "cost": total_cost}

@app.get("/indigRindig/{input_sentence}")
def generate_indig_response(
    input_sentence: str,
    indig_lang: str = default_indig_lang,
    retr_lang: str = "ch",
    top_k: int = 30,
    cluster: bool = False,
    llm: str = "claude",
    prompt: str = "id"
):
    prn_info = "[TIME]: " + datetime.now(timezone).strftime("%Y-%m-%d %H:%M:%S") + "\n"
    prn_info += "[MODE]: indigRindig\n"
    prn_info += "[IndigLang]: " + tribe2en[indig_lang] + "\n"
    prn_info += "[Parameters]: " + f"retr_lang={retr_lang}, top_k={top_k}, cluster={cluster}, llm={llm}, prompt={prompt}\n"
    prn_info += "[INPUT]: " + input_sentence + "\n"
    other_prn = ""
    
    try:
        responser, captured_output = capture_print(
            Responser, 
            indig_lang=indig_lang, 
            retr_top_k=top_k, 
            with_cluster=cluster, 
            llm_type=llm, 
            prompt_type=prompt
        )
        other_prn += "[responser extra info]: \n" + captured_output if captured_output else ""
        
        if retr_lang == "ch":
            global indig2ch_lang
            global indig2ch
            
            if indig2ch_lang != indig_lang:
                indig2ch_lang = indig_lang
                logging.info(f"[indig2ch] Switching to {indig2ch_lang}...")
                indig2ch, captured_output = capture_print(
                    IndigToChineseTranslator, 
                    indig2ch_lang, 
                    translation_base_path,  
                    tribe_code2en_path, 
                    retrieve_sentence_num, 
                    indig2ch_llm_type, 
                    indig2ch_prompt_path, 
                    levenshtein_threshold, 
                    word_in_phrases_limit
                )
                logging.info(captured_output) if captured_output else None
                logging.info("Switching completed.")
                logging.info("-"*100)
            
            result, captured_output = capture_print(indig2ch.translate, input_sentence)
            ch_input_mt = result[0]
            other_prn += "[indig2ch extra info]: \n" + captured_output + "\n" if captured_output else ""
            
            result, captured_output = capture_print(responser.chRch, input_sentence, ch_input_mt)
            indig_resp, ch_resp_corpus = result
            other_prn += "[responser.chRch extra info]: \n" + captured_output if captured_output else ""
            
        elif retr_lang == "indig":
            result, captured_output = capture_print(responser.indigRindig, input_sentence)
            indig_resp, ch_resp_corpus = result
            other_prn += "[responser.indigRindig extra info]: \n" + captured_output if captured_output else ""
            
        else:
            raise ValueError(f"Unknown retrieval language: {retr_lang}")
        
        prn_info += "[OUTPUT]: " + indig_resp + "\n"
        prn_info += "[OUTPUT]: " + ch_resp_corpus + "\n"
        prn_info += other_prn+"\n" if other_prn else ""
        prn_info += "-"*100
        logging.info(prn_info)
        total_cost = get_cost()
        reset_cost()
        
        return {
            "response": indig_resp,
            "translation": ch_resp_corpus,
            "cost": total_cost
        }
    except Exception as e:
        error_message = f"Error: {e}"
        logging.error(error_message, exc_info=True)
        return {"error": "Internal server error"}

logging.info("Initialization completed, server is running...")
logging.info("="*100)
