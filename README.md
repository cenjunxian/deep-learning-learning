# Deep Learning Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/github/license/cenjunxian/deep-learning-learning)](./LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/cenjunxian/deep-learning-learning/ci.yml?branch=main)](./.github/workflows/ci.yml)

Deep Learning Learning is a structured PyTorch learning lab for building deep learning fundamentals as real engineering practice.

The repository is not a course assignment collection. It is designed as a growing engineering project with reusable training loops, evaluation utilities, visualization helpers, and independently runnable model experiments.

## Scope

- PyTorch Basics
- CNN
- RNN
- LSTM
- Transformer
- AutoEncoder
- Training Pipeline
- Evaluation
- Visualization

## Repository Layout

```text
deep-learning-learning/
├── src/deep_learning_learning/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── training/
│   └── visualization/
├── models/
│   ├── cnn/
│   ├── rnn/
│   ├── lstm/
│   ├── transformer/
│   └── autoencoder/
├── pytorch-basics/
├── configs/
├── docs/
├── examples/
└── tests/
```

## Quick Start

```bash
pip install -r requirements.txt
python models/cnn/train.py --epochs 1
python models/cnn/infer.py
```

The examples use synthetic data by default. This keeps the project runnable without downloading external datasets.

## Model Experiments

| Model | Training | Inference |
| --- | --- | --- |
| CNN | `python models/cnn/train.py` | `python models/cnn/infer.py` |
| RNN | `python models/rnn/train.py` | `python models/rnn/infer.py` |
| LSTM | `python models/lstm/train.py` | `python models/lstm/infer.py` |
| Transformer | `python models/transformer/train.py` | `python models/transformer/infer.py` |
| AutoEncoder | `python models/autoencoder/train.py` | `python models/autoencoder/infer.py` |

## Engineering Principles

- Use small, runnable experiments.
- Keep model code separate from training code.
- Prefer reusable utilities over copy-pasted scripts.
- Track progress honestly without claiming benchmark results.
- Keep every example executable on CPU.

## Roadmap

- Add real datasets such as MNIST and IMDB when needed.
- Add checkpoint saving and model cards.
- Add experiment logging with TensorBoard or Weights & Biases.
- Add attention visualization for Transformer experiments.
- Add evaluation reports and error analysis examples.

## License

MIT License. See [`LICENSE`](./LICENSE).

## Contributing

Small improvements are welcome. Please keep examples runnable and avoid adding large datasets or generated artifacts to the repository.
