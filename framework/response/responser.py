import json
import logging
import configparser
from collections import defaultdict
from typing import List, Tuple, Dict

from pyserini.search.lucene import LuceneSearcher

from llm.llm_factory import LLMFactory
from response.utils import tokenize, parse_int

class Responser:
    def __init__(self, indig_lang: str, retr_top_k: int, with_cluster: bool, llm_type: str, prompt_type: str):
        """
        Initialize the Responser class.

        Args:
            indig_lang (str): Language code of the Indigenous language input by the user.
            retr_top_k (int): Maximum number of sentences returned during retrieval.
            with_cluster (bool): Whether to use clustering to optimize the retrieval process.
            llm_type (str): Type of LLM model to use.
        """
        self.indig_lang = indig_lang
        self.top_k = retr_top_k
        self.with_cluster = with_cluster
        self.llm_type = llm_type
        self.prompt_type = prompt_type
        self.config = configparser.ConfigParser()

        self.config.read("config/config.ini", encoding="utf-8")
        self.config.defaults()['indig_lang'] = indig_lang
        
        dialogue_list_path = self.config.get('response', 'dialogue_list')
        tribe_code2en_path = self.config.get('tribePath', 'tribe_code2en')
        
        with open(dialogue_list_path, 'r', encoding='utf-8') as f:
            self.dialogue_list = json.load(f)
        with open(tribe_code2en_path, 'r', encoding='utf-8') as f:
            self.indig_lang_name = json.load(f)[indig_lang]

        self.sim_sentences = []
        self.seen_sentences = set()
        self.title_to_sentences: Dict[str, List[str]] = defaultdict(list)

    def chRch(self, indig_input: str, ch_input: str) -> Tuple[str, str]:
        """
        Generate a response using Chinese retrieval.

        Args:
            indig_input (str): Indigenous-language sentence input by the user.
            ch_input (str): Translated Chinese input.

        Returns:
            Tuple[str, str]: Indigenous-language response and its corresponding Chinese translation.
        """
        sim_sentences = self._retrieve_response('ch', ch_input)
        indig_response, ch_response = self._select_response(f"{indig_input}({ch_input})", sim_sentences)

        return self._find_sim_sentence(indig_response, ch_response, sim_sentences, 'ch')
    
    def indigRindig(self, indig_input: str) -> Tuple[str, str]:
        """
        Generate a response using Indigenous-language retrieval.

        Args:
            indig_input (str): Indigenous-language sentence input by the user.

        Returns:
            Tuple[str, str]: Indigenous-language response and its corresponding Chinese translation.
        """
        sim_sentences = self._retrieve_response('indig', indig_input)
        indig_response, ch_response = self._select_response(indig_input, sim_sentences)

        return self._find_sim_sentence(indig_response, ch_response, sim_sentences, 'indig')
    
    def _get_documents(self, searcher: LuceneSearcher, doc_id: str) -> Dict:
        """Fetch the raw document from the retriever."""
        raw_doc = searcher.doc(doc_id).raw()
        data = json.loads(raw_doc)
        return data
    
    def _retrieve_response(self, lang: str, input_sentence: str) -> List[List[str]]:
        """
        Retrieve sentences from the index and return the results.

        Args:
            lang (str): Language type for retrieval ('ch' or 'indig').
            input_sentence (str): Input sentence used for retrieval.

        Returns:
            List[List[str]]: List of retrieved sentences and translations.
        """
        logging.info(f"Starting retrieval with top_k set to {self.top_k}...")
        
        searcher = None
        ch_index_path = self.config.get('response', 'ch_index_path')
        indig_index_path = self.config.get('response', 'indig_index_path')
        
        if lang == 'ch':
            searcher = LuceneSearcher(ch_index_path)
            searcher.set_language('zh')
        elif lang == 'indig':
            searcher = LuceneSearcher(indig_index_path)

        hits = searcher.search(input_sentence, k=self.top_k)
        doc_ids = [hit.docid for hit in hits]
        logging.info(f"Searcher returned {len(doc_ids)} results.")

        no_next_sentence_count = 0

        for doc_id in doc_ids:
            data = self._get_documents(searcher, doc_id)
            section_num = data['section']
            # title = data['title'] # cluster not needed for now
            raw_amis = data['contents'] if lang == 'indig' else data['translation']
            raw_chinese = data['contents'] if lang == 'ch' else data['translation']
            
            try:
                for num, sentence in enumerate(self.dialogue_list[section_num]):
                    if sentence[0] == raw_amis and sentence[1] == raw_chinese:
                        retr_sentence = self.dialogue_list[section_num][num]
                        
                        # Current sentence
                        if tuple(retr_sentence) not in self.seen_sentences:
                            self.seen_sentences.add(tuple(retr_sentence))
                            self.sim_sentences.append(retr_sentence)
                            # self.title_to_sentences[title].append(retr_sentence) # cluster not needed for now
                            
                        # Next sentence
                        try:
                            next_sentence = self.dialogue_list[section_num][num + 1]
                            
                            if tuple(next_sentence) not in self.seen_sentences:
                                self.seen_sentences.add(tuple(next_sentence))
                                self.sim_sentences.append(next_sentence)
                                # self.title_to_sentences[title].append(next_sentence) # cluster not needed for now

                        except IndexError:
                            no_next_sentence_count += 1

                        break
            except IndexError:
                pass

        logging.info(f"Retrieved {len(self.sim_sentences)} sentences.")

        # if self.with_cluster: # cluster not needed for now
        #     max_title = max(self.title_to_sentences, key=lambda x: len(self.title_to_sentences[x])) # cluster not needed for now
        #     self.sim_sentences = self.title_to_sentences[max_title] # cluster not needed for now

        logging.info(f"Total sentences in sim_sentences: {len(self.sim_sentences)}")
        return self.sim_sentences
   
    def _find_sim_sentence(self, indig_response: str, ch_response: str, sim_sentences: List[List[str]], lang: str) -> List[str]:
        """Find the most similar sentence pair in the sim_sentences pair list according to the specified language."""
        
        # Round 1: Exact match
        for pair in sim_sentences:
            if (pair[0], pair[1]) == (indig_response, ch_response):
                return pair 
            
        idx = 0 if lang == 'indig' else 1
        target = indig_response if lang == 'indig' else ch_response
        
        target_tokens = set(tokenize(target))
        best_pair = None
        max_overlap = 0
        
        # Round 2: Fuzzy match
        for pair in sim_sentences:
            sentence_tokens = set(tokenize(pair[idx]))
            overlap = len(target_tokens.intersection(sentence_tokens))
            if overlap > max_overlap:
                best_pair = pair
                max_overlap = overlap
                
        return best_pair if best_pair is not None else [indig_response, ch_response]
    
    def _get_prompt(self, input_sentence: str, sim_sentences: List[List[str]]) -> str:
        """Get the corresponding prompt file according to the specified prompt type."""
        prompt_path = self.config.get('response', 'prompt_path')
        prompt_path = prompt_path.format(prompt_type=self.prompt_type)
        try:
            with open(prompt_path, 'r', encoding='utf-8') as file:
                prompt_content = file.read()
            return prompt_content.format(indig_lang=self.indig_lang_name, input_sentence=input_sentence, option_sentence=sim_sentences)
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file {prompt_path} not found, please check whether the file exists.")
            
    def _select_response(self, input_sentence: str, sim_sentences: List[List[str]]) -> Tuple[str, str]:
        """
        Use the LLM to select a response.

        Args:
            input_sentence (str): Sentence input by the user.
            sim_sentences (List[List[str]]): List of retrieved sentences.

        Returns:
            Tuple[str, str]: Indigenous-language response and its corresponding Chinese translation.
        """
        llm = LLMFactory.get_llm(self.llm_type)
        
        # if self.llm_type == 'gpt':
        #     llm = GPT()
        # elif self.llm_type == 'claude':
        #     llm = Claude()
        # elif self.llm_type == 'ollama':
        #     llm = Ollama(model_name='jcai/llama3-taide-lx-8b-chat-alpha1:f16')
        # else:
        #     raise ValueError(f"Unsupported LLM type: {self.llm_type}")
        
        try:
            if self.prompt_type == 'id':
                sim_sentences_dict = {str(i): sentence for i, sentence in enumerate(sim_sentences)}
                prompt = self._get_prompt(input_sentence, sim_sentences_dict)
                
                response = llm.get_response(prompt, json_mode=True)
                response_id = response.get("id", "")
                index = parse_int(response_id)
                # experiment0310
                if isinstance(index, str):
                    logging.error(f"Failed to parse index, raw LLM response: {response}")
                    return str(sim_sentences_dict)+index, "解析失敗"

                if 0 <= index < len(sim_sentences):  # Ensure index is within a valid range
                    return sim_sentences[index]
                elif index == -1:
                    logging.error(f"Failed to parse index, raw LLM response: {response}")
                else:
                    logging.error(f"index out of range, raw LLM response: {response}")
            else:
                prompt = self._get_prompt(input_sentence, sim_sentences)
                response = llm.get_response(prompt, json_mode=True)
                
                return response.get("selected_response", ""), response.get("translation", "")
            
        except Exception as e:
            logging.error(f"Error occurred while the LLM was selecting a response: {e}", exc_info=True)
            indig_response, ch_response = "", ""
            
        return indig_response, ch_response

if __name__ == "__main__":
    responser = Responser(indig_lang="CAA", retr_top_k=30, with_cluster=False, llm_type='ollama:llama3.3:latest', prompt_type='direct')
    
    # Demo (indigRindig): retrieve a response directly in the indigenous language.
    # indig_input = "<indigenous-language input sentence>"
    # indig_response, ch_response = responser.indigRindig(indig_input)
    # print("Indig Input:", indig_input)
    # print("Indig Response:", indig_response)
    # print("Chinese Response:", ch_response)

    # Demo (chRch): provide an indigenous-language input and its pivot (Chinese)
    # translation, then select a response via Chinese retrieval.
    indig_input = "<indigenous-language input sentence>"
    ch_input = "<Chinese translation of the input>"
    indig_response, ch_response = responser.chRch(indig_input, ch_input)
    print("Indig Response (with Chinese retrieval):", indig_response)
    print("Chinese Response (with Chinese retrieval):", ch_response)