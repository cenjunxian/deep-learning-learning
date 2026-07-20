# RNN Experiment

This experiment implements a vanilla recurrent neural network for sequence classification.

## What It Covers

- token embeddings
- recurrent hidden states
- sequence classification
- limitations of simple RNNs

## Run Training

```bash
python models/rnn/train.py --epochs 1
```

## Run Inference

```bash
python models/rnn/infer.py
```

## Notes

The script uses synthetic integer sequences so it can run on CPU without external data.
