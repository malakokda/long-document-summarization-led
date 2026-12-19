# Long-Document Summarization with a Fine-tuned LED Transformer

Abstractive summarization of full scientific papers. We fine-tune **LED (Longformer Encoder-Decoder)**, `allenai/led-base-16384`, to write the abstract of an arXiv paper from its body text. LED reads 4,096 tokens in one pass, four times BART's 1,024-token limit, which matters because the median arXiv paper is about 5,590 tokens long.

Deep Learning final project, Topic #22 (Transformer track), Alexandria National University, 2026–2027.
Team: Malak Okda · Salma Ashraf

## Results

Fine-tuned for one epoch on 2,000 arXiv papers (30 minutes on one Kaggle T4 GPU), evaluated on 100 held-out papers.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | Avg. summary (words) |
| --- | --- | --- | --- | --- | --- |
| Lead-6 extractive baseline | 34.96 | 9.08 | 31.30 | 78.01 | 145 |
| LED before fine-tuning | 35.67 | 9.24 | 32.42 | 77.71 | 206 |
| **LED after fine-tuning** | **42.68** | **15.24** | **38.72** | **81.65** | 111 |

Validation loss fell from 2.99 to 2.75 (perplexity 15.6).

### Bonus: does reading more of the paper help?

The 40 longest test papers (6,318–24,907 tokens), summarized with the input cut at different lengths:

| Tokens read | ROUGE-1 | ROUGE-2 | ROUGE-L |
| --- | --- | --- | --- |
| 1,024 (BART's limit) | 41.83 | 13.71 | 37.43 |
| 2,048 | 44.04 | 15.41 | 39.75 |
| 4,096 (training length) | 43.35 | 15.70 | 39.33 |
| 8,192 | **44.35** | **16.30** | **40.47** |

### Bonus: Arabic summaries

The English summary from LED is translated with MarianMT (`Helsinki-NLP/opus-mt-en-ar`). The general meaning comes through, but rare technical terms are often mistranslated.

## Repository contents

| Path | What it is |
| --- | --- |
| `notebooks/01_led_finetuning.ipynb` | Main pipeline: dataset, preprocessing, LED architecture, fine-tuning, evaluation, unseen documents |
| `notebooks/02_bonus_experiments.ipynb` | Input-length experiment and Arabic summaries; loads the model saved by notebook 01 |
| `notebooks/03_bart_news_baseline.ipynb` | Earlier approach: BART-base fine-tuned on CNN/DailyMail news, used for comparison |
| `report/Text_Summarization_of_Long_Documents_with_LED.pdf` | Full project report |

## How to run

The notebooks were written for **Kaggle** (GPU T4, Internet on).

1. Run `01_led_finetuning.ipynb` with **Save & Run All**. It downloads `ccdv/arxiv-summarization` from Hugging Face, fine-tunes LED (about 40 minutes in total) and saves the model to `/kaggle/working/led-summarizer`.
2. In `02_bonus_experiments.ipynb`, use **Add Input → Your Work** to attach the output of notebook 01, then run all cells (about 5–20 minutes).
3. `03_bart_news_baseline.ipynb` runs on its own (about 1.5 hours on Kaggle).

To run locally instead, install the packages in `requirements.txt` and use a CUDA GPU with at least 16 GB of memory.

## Dataset and model

- Data: [arXiv summarization dataset](https://huggingface.co/datasets/ccdv/arxiv-summarization) (Cohan et al., 2018)
- Model: [allenai/led-base-16384](https://huggingface.co/allenai/led-base-16384) (Beltagy et al., 2020)
- Translation: [Helsinki-NLP/opus-mt-en-ar](https://huggingface.co/Helsinki-NLP/opus-mt-en-ar)

## Limitations

- 68% of the papers are longer than the 4,096 tokens used in training, so their endings were not read.
- Training used about 1% of the dataset for one epoch, and the test set has 100 papers.
- ROUGE measures word overlap, not factual correctness, so summaries can contain unsupported details.
