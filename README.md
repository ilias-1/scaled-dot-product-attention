# Scaled Dot-Product Attention

A clean PyTorch implementation of the attention mechanism that powers transformers. This is the core building block from "Attention Is All You Need" from Google.

## What's Inside

A Jupyter notebook with the essential attention function:

```python
Attention(Q,K,V) = softmax(QK^T/√d_k)V
```


## Quick Start

```bash
jupyter notebook scaled_dot_product_attention.ipynb
```

The notebook walks through:
- Basic attention computation
- Causal masking for decoders
- Comparison with PyTorch's built-in version

## Why This Matters

This simple function is what lets models like GPT and BERT understand relationships between words which have been turned into tokens and then embeddings. 

Each embedding is then broken down into query, key and value. The queries and keys are multiplied together, then scaled by √d_k to normalize the attention scores before softmax.