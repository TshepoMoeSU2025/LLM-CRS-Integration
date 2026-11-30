# A Comparative Evaluation of Lightweight LLM Integration Architectures for Multi-Turn Conversational Recommendation

Research code for the MEng (Structured) research assignment in Industrial Engineering, Stellenbosch University. This study evaluates memory and retrieval augmentation, per-candidate scoring, and a parallel generative recommendation branch against non-LLM baselines on ReDial and OpenDialKG under single-GPU constraints.

## Repository structure

| Directory | Content |
| --- | --- |
| `preprocessing/` | Dataset preparation and validation |
| `baselines/` | Popularity, KBRD and KBRD-style recommenders; candidate extraction |
| `reranker/` | Memory and retrieval-augmented scoring |
| `parallel_branch/` | Generative recommendation outside the fixed pool |
| `experiments/` | Backbone, context-size and efficiency experiments |
| `reply_quality/` | Reply generation and lexical/rubric evaluation |
| `grounding/` | Grounding metrics and agreement analysis |
| `analysis/` | Evaluation and statistical scripts |
| `hpc/` | Cluster experiment scripts and PBS job files |
| `configs/` | Schemas, environment setup and reusable utilities |
| `figures/` | Research figure-generation code |
| `data/` | Upstream data access instructions |

## Running the code

1. Obtain the datasets following `data/README.md` and arrange the inputs expected by the relevant notebook.
2. Use the original notebook installation cells and platform-specific dependencies. `requirements.txt` is a starting list rather than a tested lockfile. ReDial KBRD uses a separate legacy CRSLab environment (`baselines/kbrd_redial/README.md`).
3. Prepare the fixed evaluation samples and candidate lists, then execute the appropriate baseline and experimental conditions. Do not combine development, validation and test outputs.
4. Use the relevant scoring and analysis code on saved outputs. HPC PBS files are historical examples; review queue, GPU binding, resources and paths before submission. Do not submit every job indiscriminately.

The experiments were carried out across Google Colab, Kaggle and HPC1. Some supplementary analyses ran in separate Python environments. Notebook outputs are cleared. Paths and platform-specific setup may need adapting. The statistical scripts in `analysis/statistics/` include the recovered original computational routines with path-only adaptations where necessary. Some final routines depend on intermediate outputs and local orchestration not included here. This is a research-code collection, not a fully automated or independently certified end-to-end pipeline. Alternative research notebook implementations are retained where the exact executed revision has not been established.

## Evaluation code

| Results in the research assignment | Relevant code |
| --- | --- |
| ReDial recommendation, candidate coverage, fusion and context experiments (Tables 4.2–4.9) | `baselines/`, `reranker/redial/`, `experiments/`, `parallel_branch/redial/`, `hpc/crs_run_redial/`, `hpc/crs_run_arms/`, `hpc/rdpool/`, `analysis/statistics/rd_all_heldout.py` |
| OpenDialKG recommendation and baseline comparisons (Tables 4.10–4.16) | `baselines/kbrd_opendialkg/`, `reranker/opendialkg/`, `parallel_branch/opendialkg/`, `hpc/crs_run/`, `analysis/statistics/od_mistral_score.py`, `analysis/statistics/verify_odpar2_test.py` |
| Lexical and judged reply quality (Tables 4.17–4.20) | `reply_quality/`, `hpc/odgen/`, `hpc/judge/` |
| Computational cost and validity (Tables 4.21–4.23) | `experiments/efficiency_and_context/`, `hpc/`, `parallel_branch/` |
| Retrieval, faithfulness, preference and agreement (Tables 4.24–4.29) | `analysis/statistics/od_retrieval.py`, `analysis/statistics/od_retrieval_supplement.py`, `grounding/` |

The map identifies related code, not a guarantee that every numerical cell can be recreated from this repository alone. The original Table 4.6 analysis used 20,000 bootstrap draws and 200,000 random sign flips with seed 1; the OpenDialKG primary ranking analysis used 10,000 bootstrap draws and seed 0. The historical OpenDialKG lexical analysis used a different NLTK environment from a later replay; small numerical differences remain. The original response-generation and evaluation records are retained privately. The manual agreement script expects a private answer key. No model inference was repeated for the later verification work.

## Data availability

This repository contains the experimental implementations, configurations and evaluation scripts supporting the research assignment. Instructions for obtaining the datasets from their original sources are provided in `data/README.md`. Original model outputs are retained separately. Third-party software and datasets remain subject to their respective terms.
