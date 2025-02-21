import os
import pandas as pd
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from gensim.utils import simple_preprocess

class DocumentIterable:
    def __init__(self, parquet_dir):
        self.parquet_dir = parquet_dir

    def __iter__(self):
        file_paths = [os.path.join(self.parquet_dir, f) for f in os.listdir(self.parquet_dir) if f.endswith('.parquet')]
        for file_path in sorted(file_paths):
            df = pd.read_parquet(file_path)
            df.dropna(subset=['text'], inplace=True)
            for index, row in df.iterrows():
                yield TaggedDocument(words=simple_preprocess(row['text']), tags=[f"{os.path.basename(file_path)}_{index}"])

# Initialize the Doc2Vec model
model_d2v = Doc2Vec(vector_size=128, window=5, min_count=2, workers=4, epochs=10)

# Specify your parquet directory
parquet_dir = "/media/lenos/Datasets/ScientificPaper/finetuning_arxiv"

# Create an instance of the DocumentIterable class
documents_iterable = DocumentIterable(parquet_dir)

# Build the vocabulary
model_d2v.build_vocab(documents_iterable)

# Train the model
model_d2v.train(documents_iterable, total_examples=model_d2v.corpus_count, epochs=model_d2v.epochs)

# Save the trained model
model_save_path = "/media/lenos/Datasets/ScientificPaper/full_doc2vec_wiki_model.d2v"
model_d2v.save(model_save_path)
print(f"Model saved to {model_save_path}")
