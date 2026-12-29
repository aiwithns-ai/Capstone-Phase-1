# Predicting Product Prices from Text: ML vs. LLMs vs. Retrieval

**Capstone Project – Phase I (DA487) · B.Sc. (Honours) Data Science & AI, IIT Guwahati · Sep–Dec 2026**

How well can a model price a product from its text description alone, and do you really need an expensive frontier LLM to do it?
I benchmarked **16 approaches** on **22,000 Amazon products**, from bag-of-words tree ensembles to GPT-5.1, under one fair evaluation protocol.

📄 [**Full report (PDF)**](report/Capstone_Phase1_Report.pdf) · 🎥 [**Video walkthrough**](https://youtu.be/4C60GkQ9HtM) · 🌐 [Portfolio](https://naman-portfolio-d1zc.vercel.app/)

---

## Key results

| | |
|---|---|
| **30% lower error** | Retrieval-augmented GPT-4o-mini cut mean absolute error from **$74.66** (best traditional model, random forest) to **$52.20** on 1,000 test products. |
| **Small model, frontier accuracy** | With 5 retrieved examples, low-cost GPT-4o-mini matched GPT-5.1 with high reasoning (**$43.39 vs. $43.48** MAE on the same 200 products). |
| **Statistically tested** | A paired bootstrap (10,000 resamples) showed retrieval significantly reduced relative error (RMSLE −0.061, 95% CI [0.031, 0.094]); the dollar-error gain was borderline. |
| **Knowledge beats features** | Swapping word counts for sentence embeddings did *not* help tree models; LLMs win mainly through prior knowledge of products and prices. |

### Results on the 1,000-product test set

| Method | MAE $ ↓ | RMSLE ↓ | Hit rate ↑ | R² ↑ |
|---|---:|---:|---:|---:|
| Constant (training mean) | 108.47 | 1.164 | 0.185 | −0.001 |
| Bag-of-words + linear regression | 86.08 | 1.294 | 0.382 | 0.329 |
| Bag-of-words + gradient boosting | 79.02 ± 0.74 | 0.914 | 0.420 | 0.379 |
| Bag-of-words + random forest | 74.66 ± 0.27 | 0.803 | 0.485 | 0.360 |
| Embeddings + ridge (log price) | 76.86 | 0.783 | 0.510 | 0.234 |
| kNN (mean of 5 retrieved prices) | 73.67 | 0.778 | 0.503 | 0.413 |
| GPT-4o-mini, zero-shot | 55.85 | 0.601 | 0.624 | 0.516 |
| **GPT-4o-mini + 5 retrieved examples** | **52.20** | **0.540** | **0.665** | **0.571** |

*Hit rate = share of predictions within $40 or 20% of the true price. Models with randomness: mean ± std over 5 seeds. Full table, frontier-model comparison and error analysis are in the report.*

---

## Approach

```
Product summary ──► Bag-of-words (2,000 words) ──► Linear reg. / Random forest / Gradient boosting / Neural net ─┐
      │                                                                                                          │
      ├──────────► MiniLM sentence embedding (384-d) ──► Ridge / RF / Boosting                                    ├──► Evaluation
      │                         │                                                                                 │    1,000 test items
      │                         └──► Retrieve 5 most similar training products ──► LLM prompt with 5 priced examples ┤    4 metrics, 5 seeds
      │                                                  └──► kNN control (mean of 5 prices)                       │    paired bootstrap
      └──────────► Frontier & low-cost LLMs, zero-shot (GPT-5.1, GPT-6 Luna, GPT-4o-mini) ────────────────────────┘
```

- **Data:** curated subset of Amazon Reviews 2023 (`ed-donner/items_lite`), 8 categories, prices up to $1,000; fixed splits of 20,000 train / 1,000 validation / 1,000 test.
- **Retrieval-augmented prompting:** for each product, the 5 training products with the highest cosine similarity are added to the prompt with their real prices. A kNN control (averaging those 5 prices, no LLM) checks that the LLM adds value beyond the retrieved prices, and it does.
- **Fair evaluation:** hyperparameters chosen on the validation set only; test set used once for final scoring; 4 metrics (MAE, RMSLE, hit rate, R²); 5 seeds for stochastic models; all LLM replies cached for reproducibility.
- **Error analysis:** every model regresses towards the mean, under-pricing expensive products and over-pricing cheap ones. LLMs are far more accurate on cheap items; retrieval helps most above $25.

## Repository structure

```
├── 01_baselines_traditional_ml.ipynb        # Random, constant, linear regression, bag-of-words, RF, boosting
├── 02_neural_network_and_frontier_llms.ipynb # PyTorch neural net, zero-shot GPT-5.1 / GPT-6 Luna / GPT-4o-mini
├── 03_sentence_embeddings.ipynb             # MiniLM embeddings + ridge / RF / boosting
├── 04_retrieval_augmented_prompting.ipynb   # Retrieval prompting and kNN control
├── 05_eda_and_error_analysis.ipynb          # EDA, error by price range & category, bias, bootstrap test
├── pricer/                                  # Helper package (evaluator, items)
├── results/                                 # Saved predictions and metrics for every model
├── figures/                                 # Figures used in the report
├── course_reference/                        # Original course notebooks, for comparison
└── report/                                  # Final report (PDF)
```

## Run it yourself

```bash
git clone https://github.com/aiwithns-ai/Capstone-Phase-1.git
cd Capstone-Phase-1
uv sync                      # or: pip install -r requirements.txt
```

Create a `.env` file with your own key (never commit it):

```
OPENAI_API_KEY=your-key-here
```

Then run the notebooks in order (01 → 05). Traditional models train in minutes on a laptop without a GPU. Saved results in `results/` let you reproduce the tables without calling any paid API.

**Tech stack:** Python 3.12 · scikit-learn · PyTorch · Sentence-Transformers · Hugging Face Datasets · LiteLLM · pandas · Matplotlib

## What's next

| Phase | Course | Goal |
|---|---|---|
| **I** ✅ | DA487 | Reproducible benchmark of traditional ML, frontier LLMs and retrieval-augmented prompting |
| II | DA488 | Fine-tune a small open-source LLM with **QLoRA** and test whether it matches frontier accuracy at lower cost |
| III | DA489 | Combine the best models into an **agentic pricing system** with a user interface and deployment |

## Acknowledgements

Builds on the "Price is Right" project from Ed Donner's *LLM Engineering* course, which supplied the curated dataset, helper code and baseline notebooks. The extended evaluation, sentence-embedding models, retrieval-augmented prompting, kNN control, error analysis and significance testing are my own work; see Section 1 of the report for the full breakdown.

---

**Naman Sharma** · [GitHub](https://github.com/aiwithns-ai) · [LinkedIn](https://linkedin.com/in/naman-sharma-54844729a) · [Portfolio](https://naman-portfolio-d1zc.vercel.app/)
