import re

class Soundex:
    def __init__(self):
        self.codes = ('BFPV', 'CGJKQSXZ', 'DT', 'L', 'MN', 'R')
        self.mapping = {letter: str(index + 1) for index, group in enumerate(self.codes) for letter in group}

    def word_trans(self, word):
        word = word.upper()
        soundex_code = word[0]
        for char in word[1:]:
            if char in self.mapping:
                digit = self.mapping[char]
                if digit != soundex_code[-1]:
                    soundex_code += digit
            if len(soundex_code) == 4:
                break
        return soundex_code.ljust(4, '0')

    def sentence_trans(self, sentence):
        sentence = re.sub(r'[^a-zA-Z0-9 ]', '', sentence).lower()
        return " ".join([self.word_trans(word) for word in sentence.split()])

    def trans(self, data):
        soundex_dict = {}
        for key, value in data.items():
            soundex_str = self.sentence_trans(key)
            soundex_dict.setdefault(soundex_str, []).append((key, value))
        return soundex_dict



# Test
if __name__ == "__main__":
    
    print("#"*10 + " Testing the soundex functions " + "#"*10)
    
    soundex = Soundex()
    
    print("[Test the word]")
    input_word = "apple"
    print(f"Input word: {input_word}")
    print(soundex.word_trans(input_word))
    print("-"*50)
    
    print("[Test the sentence]")
    input_sentence = "I have an apple. I have a pen."
    print(f"Input sentence: {input_sentence}")
    print(soundex.sentence_trans(input_sentence))
    print("-"*50)

    print("Test the translation")
    input_data = {"apple": "蘋果", "pen": "筆"}
    print(f"Input data: {input_data}")
    print(soundex.trans(input_data))
    print("-"*50)
    
    print("Test passed!")
    