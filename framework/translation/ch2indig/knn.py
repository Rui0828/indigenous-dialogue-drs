import os
import re
import json
import numpy as np
import jieba
import string
import configparser
from tqdm import tqdm
from translation.ch2indig.embedding import EmbeddingModel

class KNNRetriever:
    def __init__(self, sentences_path, lexicon_path, sentence_embedding_path, lexicon_embedding_path, model_name):
        self.embedding_model = EmbeddingModel(model_name)
        self.sentences_path = sentences_path
        self.lexicon_path = lexicon_path
        self.sentence_embedding_path = sentence_embedding_path
        self.lexicon_embedding_path = lexicon_embedding_path
        
        self.all_ch2indig = self._load_json(self.sentences_path, invert=True)
        self.lexicon, self.lexicon_list = self._load_lexicon(self.lexicon_path)
        self.sentence_embeddings = self._load_embeddings(self.sentence_embedding_path, self.all_ch2indig.keys())
        self.lexicon_embeddings, self.faiss_index, self.lexicon_mapping = self._load_lexicon_embeddings()
        
        
    @staticmethod
    def _load_json(path, invert=False):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {v: k for k, v in data.items()} if invert else data
    
    @staticmethod
    def _load_lexicon(path):
        with open(path, "r", encoding="utf-8") as f:
            lexicon = list(json.load(f).items())
        lexicon_list = [w[1] for w in lexicon]
        return lexicon, lexicon_list


    def _load_embeddings(self, path, keys):
        """
        Load embeddings from a file or generate them if the file does not exist.

        Args:
            path (str): The file path to save/load embeddings.
            keys (list): A list of keys to generate embeddings for if the file doesn't exist.

        Returns:
            dict: A dictionary mapping keys to their embeddings.
        """
        if os.path.exists(path):
            embeddings = np.load(path, allow_pickle=True).item()
            print(f"Loaded embeddings successfully from {path}. Number of entries: {len(embeddings)}.")
            return embeddings

        # Generate embeddings if the file does not exist
        print(f"File not found: {path}. Generating embeddings...")
        embeddings = self.embedding_model.get_multiple_embeddings(keys)  # Generate embeddings
        np.save(path, embeddings)  # Save embeddings to file
        print(f"Embeddings generated and saved to {path}. Number of entries: {len(embeddings)}.")
        return embeddings


    def _load_lexicon_embeddings(self):
        """
        Load or generate embeddings for the lexicon and create a FAISS index.

        Returns:
            tuple: A tuple containing:
                - embeddings (list): The list of embeddings for the lexicon.
                - faiss_index: The FAISS index created from the embeddings.
                - mapping (list): A list of mappings from lexicon index to original positions.
        """
        if os.path.exists(self.lexicon_embedding_path):
            embeddings = np.load(self.lexicon_embedding_path, allow_pickle=True)
            print(f"Loaded lexicon embeddings successfully from {self.lexicon_embedding_path}. Number of entries: {len(embeddings)}.")
        else:
            # Generate embeddings if the file does not exist
            print(f"File not found: {self.lexicon_embedding_path}. Generating embeddings...")
            embeddings = []
            total_lexicons = sum(len(s) for s in self.lexicon_list)
            progress_bar = tqdm(total=total_lexicons, desc="Generating lexicon embeddings", dynamic_ncols=True)

            for sublist in self.lexicon_list:
                for lexicon in sublist:
                    cleaned_lexicon = re.sub(r"\(.*?\)", "", lexicon).strip() or lexicon  # Clean up lexicon text
                    embeddings.append(self.embedding_model.get_single_embedding(cleaned_lexicon))
                    progress_bar.update(1)

            progress_bar.close()
            np.save(self.lexicon_embedding_path, embeddings)
            print(f"Generated and saved lexicon embeddings to {self.lexicon_embedding_path}. Number of entries: {len(embeddings)}.")

        # Create FAISS index and mapping
        faiss_index = self.embedding_model.embeddings2faiss(embeddings)
        mapping = [[i, j] for i, lst in enumerate(self.lexicon_list) for j in range(len(lst))]

        return embeddings, faiss_index, mapping


    # find_similar
    def find_similar(self, term):
        embedding = self.embedding_model.get_single_embedding(term)
        _, indices = self.faiss_index.search(np.array([embedding]), k=1)
        return self.lexicon_mapping[int(indices[0][0])]

    # _find_longest_match    
    def _find_longest_match(self, sentence):
        temp_list = []
        max_len = 0
        for e, w in enumerate(self.lexicon_list):
            for e2, w2 in enumerate(w):
                if len(sentence) >= len(w2) and w2 == sentence[:len(w2)]:
                    temp_list.append([e, e2])
                    max_len = max(max_len, len(w2))

        # Check whether there is empty-string data
        if temp_list and max_len == 0:
            raise ValueError("Data Error: lexicon_list contains empty string elements.")
        
        return [item for item in temp_list if len(self.lexicon_list[item[0]][item[1]]) == max_len]


    # format_parallel_data
    def _format_parallel_data(self, data_idx):
        return f"[zh]: {'/'.join(self.lexicon_list[data_idx[0]])}\n[indig]: {self.lexicon[data_idx[0]][0]}\n\n"

    # check_not_found_sentence
    def _check_not_found_sentence(self, sentence):
        if not sentence:
            return ""
        
        seg_list = jieba.cut(sentence, cut_all=False)
        return ''.join(
            f"[*zh]: {text}\n[zh]: {'/'.join(self.lexicon_list[e[0]])}\n[indig]: {self.lexicon[e[0]][0]}\n\n"
            for text in seg_list if text.strip() and (e := self.find_similar(text))
        )

    # Look up the lexicon
    def trans(self, sentence):
        ans = ""
        cant_find_sentence = ""
        while sentence:
            index_list = self._find_longest_match(sentence)
            if index_list:
                ans += self._check_not_found_sentence(cant_find_sentence)
                cant_find_sentence = ""
                ans += ''.join(self._format_parallel_data(index) for index in index_list)
                sentence = sentence[len(self.lexicon_list[index_list[0][0]][index_list[0][1]]):]
            else:
                cant_find_sentence += sentence[0]
                sentence = sentence[1:]
        ans += self._check_not_found_sentence(cant_find_sentence)
        return ans

    # find_knn_examples_topN_sentence
    def find_knn_examples_topN_sentence(self, sentence, k):
        
        if k == 0:
            return []
        
        cp_datastore_embeddings = self.sentence_embeddings.copy()
        if sentence in cp_datastore_embeddings:
            del cp_datastore_embeddings[sentence]

        datastore_index = self.embedding_model.embeddings2faiss(list(cp_datastore_embeddings.values()))
        
        _, indices = datastore_index.search(np.array([self.embedding_model.get_single_embedding(sentence)]), k)

        return [[list(cp_datastore_embeddings.keys())[index], self.all_ch2indig[list(cp_datastore_embeddings.keys())[index]]]
                for index in indices[0]]

    # find_lexicon
    def _find_lexicon(self, sentence):
        translator = str.maketrans("，。！", "   ", string.punctuation)
        sentence_cleaned = sentence.translate(translator)

        # Remove English words and look up the Chinese lexicon
        examples = self.trans(re.sub(r'[a-zA-Z]+', '', sentence_cleaned))

        # Keep English words as-is
        for lexicon in re.findall(r'[a-zA-Z]+', sentence_cleaned):
            examples += f"[zh]: {lexicon}\n[indig]: {lexicon}\n\n"
        
        return examples

    
    # Main knn routine
    def find_knn_examples(self, sentence, k, findlexicon=True):
        examples = ''.join(
            f"[zh]: {zh_example}\n[indig]: {indig_example}\n\n"
            for zh_example, indig_example in self.find_knn_examples_topN_sentence(sentence, k)
        )

        if findlexicon:
            examples += self._find_lexicon(sentence)

        return examples



# Test
if __name__ == "__main__":
    print("Test the knn function") 
    sentence = "中興大學是一所位於台灣的優質學校"
    

    # Load the configuration
    config = configparser.ConfigParser()
    config.read("config/config.ini", encoding="utf-8")
    
    base_path = config['translation.datapath']['base_path']
    model_name = config['translation.ch2indig']['embedding_model']
    tribePath = config['tribePath']['tribe_code2en']
    
    with open(tribePath, "r", encoding="utf-8") as f:
        tribe = list(json.load(f).keys())
    
    # print(tribe)
    
    for indig_lang in tribe:
        print(f"########## [[[Test the {indig_lang} language]]] ##########")
        sentences_path = f"{base_path}/{indig_lang}_sentences.json"
        lexicon_path = f"{base_path}/{indig_lang}_lexicon.json"
        sentence_embedding_path = f"{base_path}/{indig_lang}_sentence_embeddings.npy"
        lexicon_embedding_path = f"{base_path}/{indig_lang}_lexicon_embeddings.npy"
        
        knn = KNNRetriever(sentences_path, lexicon_path, sentence_embedding_path, lexicon_embedding_path, model_name)
        
        print(knn.find_knn_examples(sentence, 1))
        print("Test Done.")
    
    
