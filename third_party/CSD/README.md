# CSD evaluation source

Source: [learn2phoenix/CSD](https://github.com/learn2phoenix/CSD).
Paper: [Measuring Style Similarity in Diffusion Models](https://arxiv.org/abs/2404.01292).

This directory contains the model definition and utilities required by the local
CSD scoring loader, with their original MIT license. Training code, datasets,
model weights and upstream examples are omitted. The local source copy did not
record an independent upstream commit.

The scorer uses the installed OpenAI `clip` package. Install the bundled source
with `python -m pip install ./third_party/CLIP` from the project root.
Download evaluation weights following the root README; weights are not bundled.
