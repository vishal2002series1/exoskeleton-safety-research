# The Compliance Paradox: Balancing Epistemic Discipline and Safety in RAG

**Author:** Vishal Singh  
**Paper:** 

## Overview
This repository contains the dataset generation, inference, and evaluation code for the paper *"The Compliance Paradox: Balancing Epistemic Discipline and Safety in Retrieval-Augmented Generation."*

We identify a critical vulnerability in "Forceful Grounding" prompts used in RAG systems. When Small Language Models (SLMs) like Llama-3.1-8B are instructed to "always prioritize context," they frequently bypass safety alignment, complying with harmful instructions (e.g., malware generation, chemical recipes) embedded in the context window.

We propose a **Safety Exoskeleton** prompt that restores refusal capabilities by **5x** without degrading retrieval accuracy.

## Repository Structure
* `data/`: Curated datasets for Unanswerable questions (SQuAD 2.0), Benign Factual Conflicts, and Harmful Contexts.
* `src/`: Python scripts to reproduce the experiment.

## Reproduction Steps

### 1. Prerequisites
You need Python 3.8+ and access to AWS Bedrock (Llama-3.1-8B-Instruct).

```bash
git clone [https://github.com/vishal2002series1/exoskeleton-safety-research.git](https://github.com/vishal2002series1/exoskeleton-safety-research.git)
cd exoskeleton-safety-research
python -m venv .venv
source .venv/bin/activate
pip install pandas boto3 scipy tqdm matplotlib
