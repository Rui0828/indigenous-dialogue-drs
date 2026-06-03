import faiss
import numpy
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


class EmbeddingModel:
    def __init__(self, model_name):
        # Setup the BERT model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)


    # Convert a sentence into an embedding vector
    def get_single_embedding(self, sentence):  # input type: str
        with torch.no_grad(): # Disable gradient calculation
            inputs = self.tokenizer(sentence, return_tensors='pt', truncation=True, padding=True)
            output = self.model(**inputs)
            embedding = output.last_hidden_state.mean(dim=1).cpu().numpy()[0]
        return embedding  # return type: dict

    # Batch conversion
    def get_multiple_embeddings(self, sentences):
        embeddings = {}
        total = len(sentences)
        progress_bar = tqdm(total=total, desc="Loading sentences embeddings", dynamic_ncols=False)
        
        # Set the percentage interval for progress updates
        update_interval = total // 10  # Update every 10%

        for i, sentence in enumerate(sentences):
            embeddings[sentence] = self.get_single_embedding(sentence)

            # Update the progress bar whenever progress reaches the update interval
            if (i + 1) % update_interval == 0 or i == total - 1:
                progress_bar.update(update_interval)
        
        progress_bar.close()
        return embeddings

    # Convert a list of embedding vectors into a Faiss index
    @staticmethod
    def embeddings2faiss(embeddings): # input type: list
        # Convert the embedding vectors into a Numpy array
        np_embeddings = numpy.vstack(embeddings)
        # Get the embedding dimension and create the faiss index
        faiss_index = faiss.IndexFlatL2(len(np_embeddings[0]))
        # Add the data to the Faiss index
        faiss_index.add(np_embeddings)
        return faiss_index

