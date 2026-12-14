# Document Embeddings for Long Texts from Transformers and Autoencoders

Code for the paper:

> L. Christou, A. Bompotas, N.-R. Kalogeropoulos and C. Makris, "Document Embeddings for Long Texts from Transformers and Autoencoders," *2025 16th International Conference on Information, Intelligence, Systems & Applications (IISA)*, Mytilene, Greece, 2025, pp. 1-7. doi: [10.1109/IISA66859.2025.11311194](https://doi.org/10.1109/IISA66859.2025.11311194)

## Summary

Sentence-BERT (SBERT) produces strong sentence embeddings but cannot take a long document as a single input. This project builds a document embedding in three steps:

1. **Split** each document into sentence chunks and embed every chunk with SBERT (`all-MiniLM-L6-v2`, 384 dimensions).
2. **Select** a small set of representative sentence embeddings per document by clustering them and keeping each cluster's medoid (4 or 8 clusters).
3. **Compress** that set of medoids into a single 128-dimensional, L2-normalised document embedding with an autoencoder.

Three autoencoder architectures are compared (`model.py`): a fully connected autoencoder, an LSTM autoencoder, and a Transformer-encoder autoencoder. They are pre-trained on Wikipedia and evaluated on arXiv document classification, where the autoencoder embeddings outperform mean-pooled SBERT in every setting, and fine-tuning the Transformer autoencoder on arXiv improves results further. A Doc2Vec model is included as an additional baseline.

## Repository layout

| Step | Script | What it does |
|---|---|---|
| 1. Data | `ChunkingWikipedia.py`, `ChunkingArxiv.py` | Stream Wikipedia (`20220301.en`) and arXiv (`ccdv/arxiv-classification`) from Hugging Face and save them as parquet partitions |
| 2. Medoids | `getMedoids.py`, `getMedoids_arxiv.py`, `runGetMedoids.py`, `runGetMedoids_arxiv.py` | Chunk documents into sentences, embed them with SBERT, cluster, and save the medoids for each partition |
| 3. Pre-training | `TrainAutoencoder.py` | Train the selected autoencoder (`simple`, `recurrent` or `transformer`) on the Wikipedia medoids |
| 4. Fine-tuning | `finetuning_Models.py`, `finetunning_models_arxiv.py` | Fine-tune a pre-trained autoencoder on arXiv medoids |
| 5. Evaluation | `testingModels.py`, `Results.ipynb` | Generate document embeddings and evaluate them on arXiv classification against the SBERT baseline |
| Baseline | `trainDoc2vecModel.py` | Train a Doc2Vec baseline |
| Models | `model.py` | Autoencoder architectures |
| Exploration | `SentenceEmbeddings.ipynb`, `arxiv+finetuning.ipynb`, `CreatingEmbeddings.py`, `embedding+Clustering.py` | Early experiments |

The `_arxiv` variants differ from the Wikipedia versions mainly in input paths and in removing the abstract from arXiv papers before chunking.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python ChunkingWikipedia.py                      # 1. download and partition data
python runGetMedoids.py                          # 2. compute medoids for every partition
python TrainAutoencoder.py                       # 3. pre-train (set model_choice inside the script)
python finetuning_Models.py                      # 4. fine-tune on arXiv
python testingModels.py                          # 5. evaluate
```

Some scripts contain absolute paths from the original machine (for example `/media/lenos/Datasets/ScientificPaper/...`). Change these to your own data folder before running. A GPU is strongly recommended for steps 2 to 4.

## Citation

If you use this code, please cite the paper (GitHub's "Cite this repository" button uses `CITATION.cff`):

```bibtex
@inproceedings{christou2025document,
  author    = {Christou, Lenos and Bompotas, A. and Kalogeropoulos, N.-R. and Makris, C.},
  title     = {Document Embeddings for Long Texts from Transformers and Autoencoders},
  booktitle = {2025 16th International Conference on Information, Intelligence, Systems \& Applications (IISA)},
  address   = {Mytilene, Greece},
  pages     = {1--7},
  year      = {2025},
  doi       = {10.1109/IISA66859.2025.11311194}
}
```

## License

MIT, see `LICENSE`.
