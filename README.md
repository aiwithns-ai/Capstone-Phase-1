# Price Prediction from Product Descriptions: Capstone Phase I (DA487)

**Naman Sharma** · BSc (Hons) Data Science & AI · IIT Guwahati

Predicting a product's price from its text description, comparing traditional machine learning,
a neural network, frontier LLMs, sentence embeddings and retrieval-augmented prompting.
This is Phase I of a three-phase capstone project.

## Credit
The data pipeline, `pricer/` helper package and course notebooks this project builds on come from
Ed Donner's *LLM Engineering* course (Week 6, "The Price is Right"). The extended evaluation
(full test set, multiple seeds, extra metrics), sentence-embedding models, retrieval-augmented
prompting, error analysis and significance testing are my own additions.

## Data
Curated subset of Amazon Reviews 2023 product metadata (McAuley Lab), published by the course
author as `ed-donner/items_lite` on Hugging Face: 20,000 train / 1,000 validation / 1,000 test items,
8 categories, prices $1–$1,000.

## Notebooks (run in order)
| Notebook | Contents |
|---|---|
| `01_baselines_traditional_ml` | Baselines, linear regression, bag-of-words, random forest, gradient boosting; 5 seeds; 4 metrics |
| `02_neural_network_and_frontier_llms` | Human baseline, neural network, frontier LLMs zero-shot |
| `03_sentence_embeddings` | Sentence-embedding features with ridge, random forest, gradient boosting |
| `04_retrieval_augmented_prompting` | kNN baseline, GPT-4o-mini zero-shot vs. with 5 retrieved similar products |
| `05_eda_and_error_analysis` | Dataset EDA, error by price range and category, bias, paired bootstrap test |

`course_reference/` holds course notebooks that were watched but not run: data curation and
preprocessing (Days 1–2; the published dataset was used instead) and frontier fine-tuning
(Day 5; OpenAI's fine-tuning platform is unavailable to new accounts).

## Setup
```bash
uv sync
```
Create a `.env` file with `HF_TOKEN` and `OPENAI_API_KEY`. On macOS, XGBoost needs `brew install libomp`.

## Outputs
- `results/`: all metrics (CSV), per-product predictions, cached LLM answers
- `figures/`: charts used in the report
# Capstone-Phase-1
