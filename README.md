# Attention Is All You Need (Almost) Implemented From Scratch

This repository contains a PyTorch implementation of the Transformer model, built to mirror the architecture described in the seminal paper "Attention Is All You Need" (Vaswani et al., 2017).

The primary goal of this project is to demonstrate a granular understanding of the Transformer architecture by implementing its core components—such as Multi-Head Attention, Positional Encoding, and the Encoder-Decoder structure—from scratch, rather than relying on pre-built high-level abstractions.

## Disclaimer
This is a "from scratch" implementation designed for educational purposes.

## Deviations from the Paper
- **Sequence Length**: Fixed at 67 to speed up training.
- **Hardware Constraints**: The original paper used the WMT 2014 English-German dataset (4.5M pairs) and trained on 8 P100 GPUs with $d_{model}=512$. This implementation uses the smaller OPUS Books dataset and reduces $d_{model}$ to 256 to accommodate training on a single GPU/CPU.

## Architectural Implementation Details

The implementation is broken down into modular components to ensure clarity and adherence to the original paper's design.

### Core Model (`model.py`)
- **Input Embeddings & Positional Encoding**: Implements standard embeddings scaled by $\sqrt{d_{model}}$ and adds sinusoidal positional encodings to inject order information into the sequence.
- **Multi-Head Attention**: A custom implementation of the scaled dot-product attention mechanism. It splits the `d_model` into multiple heads to allow the model to jointly attend to information from different representation subspaces at different positions.
- **Feed-Forward Networks**: Position-wise feed-forward networks applied to each position separately and identically.
- **Encoder & Decoder Layers**: Stacks of identical layers (default 6) composed of the sub-layers (attention + feed-forward) with residual connections and layer normalization.
- **Weight Sharing**: Implements the weight sharing between the target embedding layer and the pre-softmax linear transformation, as specified in section 3.4 of the paper.

### Data Processing (`dataset.py`)
- **BilingualDataset**: Handles the loading and preprocessing of source and target language pairs.
- **Dynamic Masking**:
    - **Encoder Mask**: Pads input sequences to ensure uniform batch processing.
    - **Decoder Mask**: Implements the causal mask (upper triangular matrix) to prevent positions from attending to subsequent positions, preserving the auto-regressive property.

### Training & Optimization (`train.py`)
- **Greedy Decoding**: A custom inference loop for generating translations token-by-token during validation.
- **Label Smoothing**: Applied in the loss function to improve generalization.
- **Custom Learning Rate Scheduler**: Implements the specific learning rate schedule (warmup followed by decay) proposed in the paper:
  $$ lrate = d_{model}^{-0.5} \cdot \min(step\_num^{-0.5}, step\_num \cdot warmup\_steps^{-1.5}) $$

## Requirements

- Python 3.x
- PyTorch
- `tokenizers` (HuggingFace)
- `datasets` (HuggingFace)
- `tqdm`
