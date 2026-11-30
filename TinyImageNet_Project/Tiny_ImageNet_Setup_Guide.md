# Tiny ImageNet setup and infrastructure

## 1. Create the Python environment

Open a WSL2 terminal and work from the repository's TinyImageNet_Project folder.
Use Python 3.10. TensorFlow and Keras 2.15 match the existing checkpoints.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If you already have the vision_portfolio Conda environment, activate it and
run the same requirements command.

## 2. Verify the RTX 3060 in WSL2

Use the WSL-compatible NVIDIA driver installed on the Windows host.
Install TensorFlow's CUDA extras in your Python environment.

```bash
nvidia-smi -L
python -m pip install "tensorflow[and-cuda]==2.15.*"
python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
```

See the TensorFlow pip installation guide at https://www.tensorflow.org/install/pip
for driver requirements and CUDA troubleshooting. The laptop profile uses CPU.

## 3. Prepare Tiny ImageNet

For a fresh download, run these commands in the project directory.

```bash
mkdir -p data
curl -fL https://cs231n.stanford.edu/tiny-imagenet-200.zip -o data/tiny-imagenet-200.zip
unzip data/tiny-imagenet-200.zip -d data
python -m src.data_loader
```

Run this check for an existing or newly organized dataset. A complete dataset
has 100,000 training images and 10,000 validation images across 200 classes.

```bash
python check_data.py
```

## 4. Run training and review the results

The CPU smoke profile trains ResNet for one epoch. The default desktop
fine-tuning profile trains EfficientNet at 224×224 in three phases and publishes
the best validation checkpoint.

```bash
python -m src.train --profile laptop
python -m src.fine_tune --profile desktop
tensorboard --logdir logs/tensorboard
```

The run checkpoints live in models/runs. Evaluation reports and training curves
are under logs. See README.md for evaluation, the notebook, and Optuna.
