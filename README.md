# Technical AI Assistant

## Project Description

This project is a domain-specific AI assistant based on
a fine-tuned GPT-2 decoder-only Transformer.

The system accepts user questions and generates technical
and educational responses.

## Technologies

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face Model Hub
- Streamlit
- GitHub

## Dataset

Databricks Dolly 15K

## Model

GPT-2

The GPT-2 model was fine-tuned using instruction-response
data for causal language modeling.

## Project Pipeline

Dataset
→ Tokenization
→ Causal Language Modeling
→ GPT-2 Fine-tuning
→ Hugging Face
→ Streamlit
→ Public Web Application

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt