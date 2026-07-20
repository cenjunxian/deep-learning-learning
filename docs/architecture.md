# Architecture

The repository is organized around a reusable experiment loop:

1. create synthetic or real data
2. build the model
3. train with a shared engine
4. evaluate results
5. visualize history

Model-specific directories stay thin and readable. Shared logic lives in `src/deep_learning_learning/`.
