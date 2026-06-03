import re
import json
import argparse
from fuzzywuzzy import fuzz
from translation.indig2ch.soundex import Soundex

class IndigRetrieval:
    def __init__(self, sentences_path, lexicon_path, retrieve_sentence_num, fuzzratio_threshold, word_in_phrases_limit):
        self.soundex = Soundex()
        self.retrieve_sentence_num = retrieve_sentence_num
        self.fuzzratio_threshold = fuzzratio_threshold
        self.word_in_phrases_limit = word_in_phrases_limit

        with open(sentences_path, "r", encoding="utf-8") as f:
            self.all_indig2ch = json.load(f)

        with open(lexicon_path, "r", encoding="utf-8") as f:
            lexicon = json.load(f)
            self.phrases = {k: "/".join(v) for k, v in lexicon.items() if len(k.split()) > 1}
            self.words = {k: "/".join(v) for k, v in lexicon.items() if len(k.split()) == 1}

        # Create soundex dictionaries
        self.all_indig2ch_soundex = self.soundex.trans(self.all_indig2ch)
        self.phrases_soundex = self.soundex.trans(self.phrases)
        self.words_soundex = self.soundex.trans(self.words)


    # find the longest common subsequence (LCS) of soundex codes
    @staticmethod
    def word_level_lcs(input_soundex_list, target_soundex_list):
        input_len, target_len = len(input_soundex_list), len(target_soundex_list)

        # LCS algorithm at word level (soundex code matching)
        dp = [[0] * (target_len + 1) for _ in range(input_len + 1)]

        for i in range(1, input_len + 1):
            for j in range(1, target_len + 1):
                if input_soundex_list[i - 1] == target_soundex_list[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        # The final value in dp table is the LCS length
        return dp[input_len][target_len]

    @staticmethod
    def adjust_score(lcs_length, input_length, target_length):
        ################## LCS ##################
        # return lcs_length
        
        ################## Jaccard similarity ##################
        
        # # Calculate Jaccard similarity to balance sentence length
        # adjusted_score = lcs_length / (input_length + target_length - lcs_length)
        
        # return adjusted_score
        
        ################## LCS proportion and length similarity ##################
        
        # Calculate the LCS proportion relative to the shorter sentence
        lcs_proportion = lcs_length / min(input_length, target_length)

        # Calculate the length similarity penalty
        length_similarity = 1 - (abs(input_length - target_length) / max(input_length, target_length))

        # Final score combines LCS proportion and length similarity
        return lcs_proportion * length_similarity
    
    
    # format translation
    @staticmethod
    def format_translation(sentences_examples, lexicon_examples):
        res = ""
        # for e in examples:
        #     if len(e) == 2:
        #         res += f"[indig]: {e[0]}\n[zh]: {e[1]}\n\n"
        #     else:
        #         res += f"[*indig]: {e[0]}\n[indig]: {e[1]}\n[zh]: {e[2]}\n\n"
        
        for e in sentences_examples:
            res += f"[indig_sentence]: {e[0]}\n[zh_sentence]: {e[1]}\n\n"
        for e in lexicon_examples:
            if len(e) == 2:
                res += f"[indig_word]: {e[0]}\n[zh_word]: {e[1]}\n\n"
            else:
                res += f"[*indig_word]: {e[0]}\n[indig_word]: {e[1]}\n[zh_word]: {e[2]}\n\n"
        return res

    def find_sentences(self, input_soundex):
        
        input_soundex_words = input_soundex.split()  # List of soundex codes for each word

        # Get the length of the input sentence
        input_length = len(input_soundex_words)

        # Initialize a list to store the match results (sentence, match_count, final_score)
        match_results = []

        # Iterate through all sentences in all_indig2ch_soundex
        for indig_sentence, examples in self.all_indig2ch_soundex.items():
            # Get the soundex code of the current sentence
            indig_sentence_soundex = indig_sentence.split()
            indig_length = len(indig_sentence_soundex)

            # Find the LCS of soundex codes at the word level
            lcs_length = self.word_level_lcs(input_soundex_words, indig_sentence_soundex)

            # Calculate the final score
            final_score = self.adjust_score(lcs_length, input_length, indig_length)

            # Append the match count along with the original sentence, examples, and final score
            match_results.append((indig_sentence, examples, lcs_length, final_score))

        # Sort the results by the final score in descending order
        match_results.sort(key=lambda x: x[3], reverse=True)

        # Return the top n matches
        return match_results[:self.retrieve_sentence_num]
    

    def find_lexicon(self, input_sentence, input_soundex):
        
        anal_cnt = []
        
        match_results = []
        input_sentence_wo_punc = re.sub(r'[^a-zA-Z0-9 ]', '', input_sentence).lower()
        unfound_words = set(input_sentence_wo_punc.split())  # List of words in the input sentence
        unf_len = len(unfound_words)
        
        # First find exactly matching words or phrases from the dataset
        ## find words examples
        to_remove = set()
        for word in unfound_words:
            # print(word, word in words)
            if word in self.words:
                match_results.append((word, self.words[word]))
                to_remove.add(word)
        for word in to_remove:
            unfound_words.remove(word)
        
        ## find phrases examples
        found_phrases_soundex = []
        candidates = {"fuzz_ratio":[], "word_in":{}}
        for phrase, data in self.phrases.items():
            
            ### pharse exactly match
            if phrase in input_sentence_wo_punc:
                match_results.append((phrase, data))
                found_phrases_soundex.append(self.soundex.sentence_trans(phrase))
                for word in phrase.split():
                    if word in unfound_words:
                        unfound_words.remove(word)
            else:
                ### pharse fuzz > threshold 
                len_of_phrase = len(phrase.split())
                for index in range(len(input_sentence_wo_punc.split()) - len_of_phrase + 1):
                    to_compare = " ".join(input_sentence_wo_punc.split()[index:index+len_of_phrase])
                    fuzz_ratio = fuzz.ratio(phrase, to_compare)
                    if fuzz_ratio > self.fuzzratio_threshold:
                        candidates["fuzz_ratio"].append((to_compare, phrase, data))
                    else:
                        ### check if the phrase contains unfound words
                        ### If some words are not in `words` and no complete phrase appears, but the word is one of the words in a phrase, also add it as a match, but the count must not exceed word_in_phrases_limit
                        for word in unfound_words:
                            if word in phrase.split():
                                if data[0] not in match_results:
                                    if word in candidates["word_in"]:
                                        if len(candidates["word_in"][word]) < self.word_in_phrases_limit:
                                            candidates["word_in"][word].add((phrase, data))
                                    else:
                                        candidates["word_in"][word] = set([(phrase, data)])
        
        
        
        # add the cnt of exact match
        anal_cnt.append(unf_len-len(unfound_words))
        unf_len = len(unfound_words)
        
        word_keys = list(candidates["word_in"].keys())
        for word in word_keys:
            if word not in unfound_words:
                del candidates["word_in"][word]
        
        # check if the fuzz_ratio candidate phrases contains unfound words     
        to_remove = set() 
        for fuzz_ratio_phrase in candidates["fuzz_ratio"]:
            check_in_unfound = False
            for word in fuzz_ratio_phrase[0].split():
                if word in unfound_words:
                    check_in_unfound = True
                    to_remove.add(word)
            
            if check_in_unfound:
                match_results.append(fuzz_ratio_phrase)
                found_phrases_soundex.append(self.soundex.sentence_trans(fuzz_ratio_phrase[1]))              
                        
        for word in to_remove:
            unfound_words.remove(word)
            if word in candidates["word_in"]:
                del candidates["word_in"][word]
        
        # add the cnt of fuzz_ratio > threshold match
        anal_cnt.append(unf_len-len(unfound_words))
        unf_len = len(unfound_words)
        
        to_remove = set()
        # add the word_in candidate phrases
        for word, phrases in candidates["word_in"].items():
            for phrase in phrases:
                match_results.append((word, phrase[0], phrase[1]))
                found_phrases_soundex.append(self.soundex.sentence_trans(phrase[0]))       
                to_remove.add(word)
                
        ## Single words
        for word in unfound_words:
            for known_word, data in self.words.items():
                if fuzz.ratio(word, known_word) >= self.fuzzratio_threshold:
                    match_results.append((word, known_word, data)) 
                    to_remove.add(word)
        
        ## remove the found words
        for word in to_remove:
            unfound_words.remove(word)
        
        ## add the cnt of word_in match and word fuzzy match
        anal_cnt.append(unf_len-len(unfound_words))
        unf_len = len(unfound_words)
        
        
        # Then use the soundex code to find words or phrases that sound the same (only those not already found in the dataset above)
        unfound_soundex = [self.soundex.word_trans(word) for word in unfound_words]
        word_soundex_correspond = {s:w for s, w in zip(input_soundex.split(), input_sentence_wo_punc.split())}
        
        # print(unfound_soundex)  
        
        # find words examples with soundex
        to_remove = []
        for word in unfound_soundex:
            if word in self.words_soundex:
                for i in self.words_soundex[word]:
                    match_results.append((word_soundex_correspond[word], i[0], i[1]))
                to_remove.append(word)

        for word in to_remove:
            unfound_soundex.remove(word)
                
        # print(unfound_soundex)
        
        # find phrases examples with soundex
        for phrase_soundex, data in self.phrases_soundex.items():
            if phrase_soundex in input_soundex and phrase_soundex not in found_phrases_soundex:
                for i in data:
                    match_results.append((" ".join([word_soundex_correspond[w] for w in phrase_soundex.split()]), i[0], i[1]))
                for word in phrase_soundex.split(): # remove the found words
                    if word in unfound_soundex:
                        unfound_soundex.remove(word)
            else:
                # If some words are not in `words` and no complete phrase appears, but the word is one of the words in a phrase, also add it as a match
                to_remove = []
                for word in unfound_soundex:
                    if word in phrase_soundex:
                        if data[0] not in match_results:
                            for data_single in data:
                                match_results.append((word_soundex_correspond[word], data_single[0], data_single[1]))
                        to_remove.append(word)
        
                for word in to_remove:
                    unfound_soundex.remove(word)
        
        # print(unfound_soundex)
        # If a word cannot be found in either words or phrases, find the word in `words` with the closest soundex code (fuzzy match)
        anal_cnt.append(unf_len-len(unfound_soundex))
        unf_len = len(unfound_soundex)
        
        for word in unfound_soundex:
            max_ratio = 0
            nearest_word = None
            
            # Use the ratio function from the fuzzywuzzy package to compute similarity
            for known_word_soundex, known_word_data in self.words_soundex.items():
                ratio = fuzz.ratio(word, known_word_soundex)
                if ratio > max_ratio:
                    max_ratio = ratio
                    nearest_word = known_word_data
            
            for data in nearest_word:
                match_results.append((word_soundex_correspond[word], data[0], data[1]))
                
            
            # remove match_results duplicates, won't change the order
            match_results = list(dict.fromkeys(match_results))
            
        anal_cnt.append(unf_len)
        
        return match_results, anal_cnt


    
    # all structures
    def retrieve_examples(self, input_sentence):
        
        # Transform input sentence to soundex codes
        input_soundex = self.soundex.sentence_trans(input_sentence)
        
        # Find sentence examples
        sentences_examples = self.find_sentences(input_soundex)  
        s_examples = [data for match in sentences_examples for data in match[1]]
        
        # Find lexicon examples
        lexicon_exp = self.find_lexicon(input_sentence, input_soundex)
        # examples.extend(lexicon_exp[0])
        w_examples = lexicon_exp[0]
        
        return self.format_translation(s_examples, w_examples), lexicon_exp[1]



# Test
if __name__ == "__main__":
    
    # Argument parser setup
    parser = argparse.ArgumentParser(description="Retrieve Indig-to-Chinese translations.")
    parser.add_argument("input_sentence", type=str, help="Input sentence to process.")
    parser.add_argument("--retrieve_sentence_num", type=int, default=5, help="Number of sentences to retrieve.")
    parser.add_argument("--fuzzratio_threshold", type=int, default=80, help="Fuzz ratio threshold for lexicon retrieval.")
    parser.add_argument("--word_in_phrases_limit", type=int, default=3, help="Limit of word in phrases.")
    args = parser.parse_args()
    
    print("#" * 30 + " Testing the retrieval functions " + "#" * 30)

    # Configuration for testing
    sentences_path = "translation/data/sentence_cleaned.json"
    lexicon_path = "translation/data/lexicon_cleaned.json"
    retrieve_sentence_num = args.retrieve_sentence_num
    fuzzratio_threshold = args.fuzzratio_threshold
    word_in_phrases_limit = args.word_in_phrases_limit

    print("[Initialize the retrieval system]")
    retrieval = IndigRetrieval(sentences_path, lexicon_path, retrieve_sentence_num, fuzzratio_threshold, word_in_phrases_limit)
    print("Retrieval system initialized.")
    print("-" * 100)

    # print("[Test sentence retrieval]")
    input_sentence = args.input_sentence
    # print(f"Input sentence: {input_sentence}")
    # input_soundex = retrieval.soundex.sentence_trans(input_sentence)
    # print(f"Soundex of input sentence: {input_soundex}")
    
    # sentence_matches = retrieval.find_sentences(input_soundex)
    # print("Retrieved sentence matches:")
    # for match in sentence_matches:
    #     print(f"Indig sentence: {match[0]}")
    #     print(f"Examples: {match[1]}")
    #     print(f"LCS length: {match[2]}")
    #     print(f"Final score: {match[3]}")
    # print("-" * 100)

    # print("[Test lexicon retrieval]")
    # lexicon_matches = retrieval.find_lexicon(input_sentence, input_soundex)
    # print("Retrieved lexicon matches:")
    # for match in lexicon_matches:
    #     print(f"Match: {match}")
    # print("-" * 100)

    print("[Test full retrieval example]")
    print(f"Input sentence: {input_sentence}")
    retrieve_result, analysis = retrieval.retrieve_examples(input_sentence)
    print("Retrieved examples:")
    print(retrieve_result)
    print("Analysis count:",analysis)
    print("-" * 100)

    print("All tests passed!")


# Example usage:
#   python -m translation.indig2ch.sdx_retrieve "<indigenous-language sentence>"
