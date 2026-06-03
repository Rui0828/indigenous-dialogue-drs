# Indigenous Translation

## Ch2amis (Chinese to Amis)
* Sentence retrieve
  * knn
* Word retrieve
* Prompting 
  * COT


## Amis2ch (Amis to Chinese)
> Main idea: Because the goal is speech recognition, the recognized words are sometimes not exactly the same (for example, a and e being mistranslated).
> In addition, low-resource languages cannot use knn, so we use the **Soundex Code**, with the goal of finding words that sound the same or similar.

### Sentence retrieve
> Everything is converted to soundex before retrieval begins
* Idea 1: LCS
  * Problem: tends to find very long but not very useful sentences.
* Idea 2: Jaccard
  * Problem: tends to find very short sentences; although they are also useful sentences, there are actually better examples.
* Idea 3: custom punishment
    > $$
    \text{Final Score} = \left( \frac{\text{LCS Length}}{\min(\text{Input Length}, \text{Target Length})} \right) \times \left( 1 - \frac{| \text{Input Length} - \text{Target Length} |}{\max(\text{Input Length}, \text{Target Length})} \right)
    $$

    * Input Sentence = the translation target sentence (the reference sentence for which you want to find similar sentences)
    * Target Sentence = a sentence retrieved from the database
    * The length difference between the retrieved Target Sentence and the sentence to be translated (Input Sentence) is used as the punishment

### Lexicon retrieve
> The lexicon is divided into words and phrases; words refers to single-word terms, and phrases refers to multi-word expressions

1. Words retrieve
   1. First, search the words in the Input sentence one by one for an exactly matching term
   2. If an exactly matching term cannot be found, convert it to a Soundex Code and then search for a single word with the same Soundex Code
   3. If a word with the same Soundex Code still cannot be found, record it as an unfound word (used later)
2. Phrases retrieve
    1. Linear Scan over all phrases in the dataset:
       1. If the phrase is contained in the Target Sentence, extract it as a reference
       2. If the sentence does not contain the complete phrase, but the phrase contains an unfound word, also extract it as a reference, and that word is removed from the unfound words
    2. Convert all phrases to soundex code and do another linear scan, retrieving with the same rules as i.a and i.b
        > Phrases already found in Step 1 will not be searched again for the same pronunciation; they are filtered out.  
        > The purpose of this step is that if some phrases are partially misspelled, Step 1 will not retrieve them, so soundex code is used to retrieve a second time.
3. Soundex fuzzy match
    > If a word cannot find a corresponding reference in either the Words retrieve or Phrases retrieve steps, it means there is no word with a similar pronunciation in the dataset at all, so as a last resort we find the word with the most similar pronunciation.  
    > What does "most similar pronunciation" mean? Find the word with the minimum fuzz ratio of the Soundex Code
    * This step only considers Words, not Phrases


