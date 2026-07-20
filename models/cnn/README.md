# CNN Experiment

This experiment implements a compact convolutional neural network for image classification.

## What It Covers

- convolution layers
- pooling
- feature extraction
- classifier heads
- supervised image training

## Run Training

```bash
python models/cnn/train.py --epochs 1
```

## Run Inference

```bash
python models/cnn/infer.py
```

## Notes

The script uses synthetic 28x28 grayscale images by default so the example can run without dataset downloads.
