# Transformer Architectures

This repository contains from-scratch PyTorch implementations of:

- **Encoder-only Transformer**
- **Decoder-only Transformer**
- **Encoder-decoder Transformer**

## `helper.ipynb`

Provides the reusable building blocks used by the other notebooks:

- `InputEmbeddings`: converts token IDs into scaled embedding vectors
- `PositionalEncoding`: adds sinusoidal position information to input embeddings
- `MultiHeadAttention`: splits embeddings into multiple heads and performs scaled dot-product attention
- `FeedForwardSubLayer`: applies two linear transformations with a ReLU activation

## `encoder.ipynb`

Implements an encoder-only Transformer architecture:

- `EncoderLayer`: applies multi-head self-attention and a feed-forward sublayer
- Residual connections around both sublayers
- `LayerNorm` after each residual connection
- `TransformerEncoder`: combines embeddings, positional encoding, and multiple encoder layers
- `ClassifierHead`: converts encoder representations into class logits

The encoder produces contextual representations for every token in the input sequence.

## `decoder.ipynb`

Implements a decoder-only Transformer architecture:

- `DecoderLayer`: applies masked multi-head self-attention and a feed-forward sublayer
- Causal masking to prevent tokens from attending to future positions
- Residual connections and layer normalization
- `TransformerDecoder`: combines target embeddings, positional encoding, decoder layers, and an output projection
- Log-softmax output for vocabulary probabilities

## `transformer.ipynb`

Combines the encoder and decoder into a complete encoder-decoder Transformer:

- `DecoderLayer`: applies masked decoder self-attention, encoder-decoder cross-attention, and a feed-forward sublayer
- Separate source and target token embeddings
- Encoder output as the keys and values for cross-attention
- Causal target masking
- Source and cross-attention masks
- Final linear projection to vocabulary probabilities
- An end-to-end `Transformer` forward pass
