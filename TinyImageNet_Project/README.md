# Tiny ImageNet training and evaluation

Train and evaluate four Keras architectures on Tiny ImageNet. The project uses
100,000 training images and 10,000 labeled validation images across 200 classes.
The official test images are unlabeled and are unused by these commands.
See [current accuracy results](#current-accuracy-results) for verified checkpoints.

## Setup

Use Python 3.10 and install the TensorFlow and Keras 2.15 stack used by the
saved checkpoints.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Linux or WSL2 with an NVIDIA GPU, use the WSL-compatible Windows driver
and install TensorFlow's CUDA extras in the same environment.

```bash
python -m pip install "tensorflow[and-cuda]==2.15.*"
nvidia-smi -L
python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
```

See the [setup guide](Tiny_ImageNet_Setup_Guide.md) for details. If the dataset
is already installed, run the last command below to verify it. With a fresh
download, organize validation first.

```bash
mkdir -p data
curl -fL https://cs231n.stanford.edu/tiny-imagenet-200.zip -o data/tiny-imagenet-200.zip
unzip data/tiny-imagenet-200.zip -d data
python -m src.data_loader
python check_data.py
```

The configured paths are `data/tiny-imagenet-200/train/<class>/images/` and
`data/tiny-imagenet-200/val/images/<class>/`. The organizer uses
`val_annotations.txt` and can also repair the older notebook's validation
layout. `check_data.py` checks training and validation class coverage and
verifies the validation annotations.

## Training

```bash
python -m src.train --profile laptop         # one-epoch CPU ResNet run
python -m src.train --profile desktop        # standard 64×64 trainer
python -m src.fine_tune --profile desktop    # three-phase 224×224 transfer learning
```

The default CLI profile is `desktop`. Set `model_type` and `pretrained` in
[config.yaml](config.yaml) to select an architecture. The standard trainer
supports all four architectures. The fine-tuning entry point accepts
ImageNet-pretrained EfficientNetV2B0 or ConvNeXtTiny. `--config path/to/config.yaml`
selects another configuration, and its relative paths resolve from the YAML
file. You can set `models_dir` and `logs_dir` in a profile to isolate a run.

| Model | Input and architecture |
| --- | --- |
| ResNet | Scratch SE-ResNet with ImageNet channel standardization |
| ViT | Scratch transformer with patch embedding, a class token, and stochastic depth |
| EfficientNetV2B0 | Optional ImageNet weights and built-in raw-pixel preprocessing |
| ConvNeXtTiny | Optional ImageNet weights and built-in raw-pixel preprocessing |

![ViT architecture](assets/vit_architecture.svg)

The input pipeline loads native images, optionally caches them, and applies
any upscaling, spatial transforms, and color augmentation. Scratch models
receive standardized images after augmentation. The standard trainer mixes
labels with MixUp or CutMix. Validation only applies the model's input
preprocessing.

![Training pipeline](assets/training_pipeline.svg)

### Transfer learning

The default configuration bicubic-upsamples 64×64 images to 224×224. The
standard desktop profile uses mixed precision for EfficientNet and float32
for ConvNeXt. The ConvNeXt accuracy-study profiles enable mixed precision.
Each phase starts from the previous phase's best checkpoint.

| Phase | Backbone | Training | Default epoch limit |
| --- | --- | --- | ---: |
| 1 | Frozen | Spatial and color augmentation with OneCycle | 20 |
| 2a | Last 200 EfficientNet layers or all ConvNeXt layers | Spatial and color augmentation with learning-rate warmup | 30 |
| 2b | Same as 2a | Adds MixUp or CutMix and reduces LR on plateaus | 80 |

![Transfer learning architecture](assets/transfer_learning_architecture.svg)

With caching enabled, the phases share one native-resolution cache for each
split. The raw tensors occupy about 5 GiB for the full dataset, plus
prefetch, shuffle, and training overhead. Caching is disabled by default.

### Checkpoints and logs

Each run keeps its own checkpoints in `models/runs/<run_id>/`. The fine-tuning
run selects the best validation checkpoint across the three phases. The
published filenames are `<architecture>_<regime>_best.keras` for standard
training and `<architecture>_finetuned_best.keras` for transfer learning.
Before replacing an existing published checkpoint, the trainer compares
validation scores on the same data. A published legacy checkpoint that is
replaced remains available under `models/archive/`.

To compare existing fine-tuning checkpoints and publish the strongest one
without starting training, run the selector.

```bash
python -m src.fine_tune --select-existing
```

Both trainers write per-epoch CSVs, learning curves, experiment summaries,
TensorBoard logs, and detailed validation reports for the current run's best
checkpoint.

```bash
tensorboard --logdir logs/tensorboard
```

## Evaluation, ensembles, and saliency

```bash
python -m src.evaluation --model models/efficientnet_finetuned_best.keras
python -m src.ensemble --tta
python -m src.ensemble --method hard --model models/resnet_scratch_best.keras --model models/efficientnet_finetuned_best.keras
python -m src.grad_cam --model models/efficientnet_finetuned_best.keras
```

Evaluation reports top-1 and top-5 validation accuracy and writes predictions,
misclassifications, per-class scores, a classification report, and a confusion
matrix. The default ensemble evaluates discovered candidates on validation
and includes one checkpoint per architecture. Repeat `--model` to choose
members explicitly. The ensemble supports soft probability averaging and
hard voting, with six optional geometric views per member. `--output DIR`
writes the same per-image and per-class reports as a single model to
`DIR/evaluation/ensemble/` and a member summary to `DIR/ensemble.json`. Saliency uses
Grad-CAM for CNNs and attention rollout for ViT.

[Model evaluation notebook](notebooks/Model_Evaluation_and_Dashboards.ipynb)
reads the same dataset and checkpoints. It displays training histories,
classification and calibration metrics, per-class accuracy, and inference
timings.

## Hyperparameter search

```bash
python -m src.hyperparameter_search --model resnet --trials 30 --epochs 10
```

Optuna uses the preprocessing and model settings for the selected architecture.
It stores the study in `optuna.db` by default and can prune trials using
intermediate validation accuracy. The configured seed covers Python, NumPy,
TensorFlow, and dataset shuffling. GPU results can still vary between runs.


## Current accuracy results

The study concluded on 1 December 2026. See [Conclusions](#conclusions).
These scores use the same 10,000 labeled images in the official Tiny ImageNet
validation split. Single models use one view per image. The ensemble averages
six geometric views per member. The earlier scores come from re-evaluating the
archived checkpoints with the same evaluation pipeline. Architecture settings
and training recipes vary across those archived runs.

| Model or variant | Earlier top-1 | Best verified top-1 | Top-5 | Published checkpoint |
| --- | ---: | ---: | ---: | --- |
| **Ensemble of DeiT III Small and ConvNeXtTiny, soft voting with six-view TTA** | 88.99% best single | **90.81%** | 98.03% | the two lower-rate checkpoints below |
| EfficientNetV2B0, gentle adaptation and classifier refit | 82.22% | **83.38%** | 95.22% | `models/efficientnet_finetuned_best.keras` |
| ConvNeXtTiny, lower-rate adaptation and classifier refit | 43.61% | **88.78%** | 97.42% | `models/convnext_finetuned_best.keras` |
| SE-ResNet, scratch | 31.75% | **56.95%** | 78.41% | `models/resnet_scratch_best.keras` |
| SE-ResNet, distilled | 31.75% scratch | **62.48%** | 83.91% | `models/resnet_scratch_distilled_best.keras` |
| ViT, DeiT III Small lower-rate adaptation and classifier refit | — | **88.99%** | 97.39% | `models/vit_pretrained_best.keras` |
| ViT, native 64×64 scratch | 11.34% | **37.50%** | 62.04% | `models/vit_scratch_best.keras` |
| ViT, native 64×64 DeiT-Tiny transfer and full-data classifier refit | 37.50% scratch | **56.60%** | 80.84% | `models/vit_native_pretrained_best.keras` |

- **EfficientNetV2B0.** The fresh transfer baseline scored 81.36% on development
  and 81.59% on official validation. Refitting its classifier yielded
  82.07% and 82.04%, respectively. A separate 11-epoch classifier refit on all
  100,000 training images used the archived EfficientNet backbone and reached
  82.51% official top-1. The 0.29-point gain amounts to 29 more correct
  predictions. The paired bootstrap 95% interval was −0.11 to +0.69 points.
  The gentler backbone adaptation subsequently reached 83.31% official top-1,
  0.80 points above the full-data refit. The paired 95% interval for that
  comparison was +0.26 to +1.35 points. Its classifier refit reached 82.65%
  on development and 83.38% official top-1, a further seven correct predictions.
  Averaging the weights of the two compatible classifier-refit checkpoints
  reached 83.11% on development and 83.33% official top-1 with 95.46% top-5.
  The single 83.38% checkpoint remains the top-1 incumbent.
- **ConvNeXtTiny.** The frozen ImageNet-1K probe reached 81.43% development
  and 80.91% official top-1. Full-backbone adaptation peaked at 84.70% on
  both splits after one epoch. As adaptation continued, development accuracy
  fell to 79.68% by epoch 11. Refitting only the head of the retained epoch-1
  model reached 86.60% on development and 86.29% on official validation, a
  1.59-point official gain over full adaptation alone. The nine-epoch refit on
  all 100,000 training images reached 86.42%, 13 more correct predictions than
  the development refit. Its paired 95% interval was −0.13 to +0.39 points.
  Continuing full-backbone adaptation from the 84.70% checkpoint at a peak
  learning rate of `2e-5` with cosine decay reached 89.12% on development at
  epoch 6 of 8. It scored 88.64% official top-1 and 97.34% top-5, 222 more
  correct predictions than the full-data refit. The paired 95% interval was
  +1.73 to +2.71 points. Averaging its weights with the earlier classifier
  refit reduced development accuracy to 88.68%. Refitting the classifier of
  the lower-rate checkpoint selected its first epoch and reached 89.16% on
  development. It scored 88.78% official top-1 and 97.42% top-5, 14 more
  correct predictions. The paired 95% interval was −0.09 to +0.38 points.
  The refit replaced the published checkpoint under the rule that keeps the
  higher official score, but the gain is within measurement noise.
- **SE-ResNet.** The width-48 scratch model trained for 75 epochs and peaked
  at 57.24% development top-1. Official top-1 rose to 58.38% at distillation
  epoch 10, 59.61% at epoch 14, and 61.12% at epoch 28. The 45-epoch run
  finished at 62.22% development and 62.48% official top-1, 5.53 points above
  the completed scratch run. Its teacher was the frozen ConvNeXt checkpoint.
  Repeating distillation from the scratch weights with the lower-rate DeiT III
  teacher and a `2e-4` peak learning rate reached 61.30% on development
  after 30 epochs, 0.92 points below the first distillation. Averaging the two
  distilled students reached 62.37% on development and 62.11% official top-1,
  so the 62.48% checkpoint remains published.
- **ViT.** DeiT III Small uses ImageNet-1K pretraining, 12 blocks of width
  384, 16×16 patches, and 224×224 inputs. Its frozen probe reached 80.41%
  development and 79.81% official top-1. Full adaptation reached 86.50%
  development and 86.54% official after one epoch. Development fell to
  81.11% by the end of warmup, and early stopping retained the epoch-1 model
  after 11 epochs. A classifier-only refit raised development to 87.72% and
  official top-1 to 87.43%. The two-epoch refit on all original training images
  scored 87.37% top-1 and 96.60% top-5, so the development refit was kept at
  that stage. Continuing full-backbone adaptation from the 86.50% checkpoint
  at a peak learning rate of `2e-5` reached 89.21% on development at epoch 7
  of 8. It scored 88.98% official top-1 and 97.23% top-5, 155 more correct
  predictions than the classifier refit. The paired 95% interval was +1.05 to
  +2.04 points. Against the lower-rate ConvNeXt model the 0.34-point lead had
  a paired interval of −0.24 to +0.92 points, so the two are statistically
  tied. The models disagree on 888 images where exactly one is correct.
  A classifier refit selected its first epoch and reached 89.35% on
  development and 88.99% official top-1 with 97.39% top-5, one more correct
  prediction. The paired 95% interval was −0.21 to +0.23 points. It is the
  strongest single checkpoint in the study and is published.
  The native model uses 64×64 inputs, 8×8 patches, and 8
  blocks of width 192. Its epoch-16 scratch snapshot reached 28.45% on
  development and 27.63% on official validation. The completed scratch run
  reached 38.34% on development and 37.50% on official validation. Distilling
  it for 55 epochs from the 86.50% DeiT III checkpoint reached 42.39% on
  development and 67.93% top-5, 4.05 points above scratch. The native DeiT-Tiny transfer probe reached 36.58% on development and
  36.70% on official validation. After five adaptation epochs it reached
  42.59% on development and 42.14% on official validation. The epoch-12
  checkpoint reached 47.78% on development and 47.08% on official validation.
  The 30-epoch transfer run finished at 50.78% development and 50.23% official
  top-1. The classifier-only refit reached 56.83% on development and 56.52%
  on official validation. The fixed-budget full-data refit reached 56.60%,
  eight more correct predictions and 19.10 points above native scratch.
  Distilling the 56.83% classifier refit from the lower-rate DeiT III teacher
  dropped development accuracy to 52.31% after one epoch. The run peaked at
  54.32% after 30 epochs, so the full-data refit remains published. All
  native variants keep the same 64×64 architecture.

### Final campaign stage

These runs started from earlier development-selected checkpoints and used the
90,000-image training split. Development accuracy chose each checkpoint.
Official validation scored the development winner of each family.

| Profile | Starting checkpoint | Teacher | Development top-1 | Official top-1 |
| --- | --- | --- | ---: | ---: |
| `convnext-gentle` | ConvNeXt adaptation, 84.70% | — | 89.12% | **88.64%** |
| `vit-deit-gentle` | DeiT III adaptation, 86.50% | — | 89.21% | **88.98%** |
| `vit-distilled` | Native ViT scratch, 38.34% | DeiT III, 86.50% | 42.39% | not scored |
| `resnet-distilled-gentle` | SE-ResNet scratch, 57.24% | `vit-deit-gentle` | 61.30% | not scored |
| `vit-native-deit-distilled` | Native DeiT-Tiny classifier refit, 56.83% | `vit-deit-gentle` | 54.32% | not scored |

Lowering the adaptation learning rate to `2e-5` helped both pretrained
backbones by more than either classifier-only or full-data refit had. Both
distillation follow-ups scored below the checkpoints they were meant to
replace. Distillation helped only the weakest student, the native scratch ViT.

### Ensemble and classifier refits

Development accuracy chose the ensemble members and whether to average six
geometric views per member. Official validation then scored the chosen
ensemble once.

| Candidate on development | Top-1 |
| --- | ---: |
| DeiT III Small + ConvNeXtTiny, lower-rate checkpoints | 90.87% |
| Same + EfficientNetV2B0 gentle classifier refit | 90.20% |
| DeiT III Small + ConvNeXtTiny with six-view TTA | **91.02%** |
| Same three models with six-view TTA | 90.01% |
| DeiT III Small + ConvNeXtTiny classifier refits with six-view TTA | 91.02% |

Adding EfficientNet lowered accuracy, and the classifier refits did not change
the ensemble, so the two original lower-rate checkpoints were kept. With TTA,
their individual official scores were 89.40% for DeiT III and 88.39% for
ConvNeXt. The ensemble reached 90.81% official top-1 and 98.03% top-5, 182
more correct predictions than the best single checkpoint, the 88.99% DeiT III
classifier refit. The paired 95% interval was +1.41 to +2.24 points.

Both classifier refits of the lower-rate checkpoints selected their first
epoch and added less than 0.3 development points. The full-data classifier
refits planned after them were therefore skipped.

### EfficientNet fine-tuning comparisons

All four follow-up trials below used the 90,000-image training split and
the same development split. The clean and mixed polish runs shared their
Phase 2a checkpoint. The Batch Normalization comparisons started from
the same Phase 1 checkpoint.

| Profile | Best development top-1 |
| --- | ---: |
| `efficientnet-clean` | 82.05% |
| `efficientnet-mixed` | 81.15% |
| `efficientnet-bn` | 80.46% |
| `efficientnet-gentle` | **82.41%** |

Clean labels led the matched polish trial by 0.90 points. The strongest new
development recipe used frozen Batch Normalization, 15-degree rotations, and
cosine decay together. It reached 83.31% official top-1 and 95.33% top-5.
An additional controlled run would be needed to attribute that result to one
of those settings. [Keras transfer learning guide](https://keras.io/guides/transfer_learning/)

### Published comparisons

| Study | Tiny ImageNet top-1 | Training setup |
| --- | ---: | --- |
| [Which Backbone to Use, Table 4](https://arxiv.org/html/2406.05612v3#S6.T4) | 83.42% ConvNeXt-Tiny and 81.35% EfficientNetV2-S | The study fine-tunes pretrained backbones and uses the larger V2-S EfficientNet variant. |
| [Vision Transformers in 2022, Table 2](https://arxiv.org/html/2205.10660#S3.T2) | 87.29% distilled DeiT-Base | The study uses an 87M-parameter model and 384×384 inputs. Local DeiT III Small uses about 22M parameters and 224×224 inputs. |
| [ICLR 2026 distillation study, Table 4](https://openreview.net/pdf?id=YZGBnZbMYN) | 58.47% scratch, 62.40% deterministic distillation, 64.77% Bayesian distillation | The study uses a ResNet-18 student and a ResNet-34 teacher. |

Each paper uses its own training and checkpoint-selection protocol. These
figures provide context for the local results.

## Conclusions

The study met its goal. Every architecture was trained, selected on a held-out
development split, and verified on official validation. Each transfer model
matches or exceeds the published reference for its setup.

| Family | Official top-1 | Published reference | Outcome |
| --- | ---: | --- | --- |
| DeiT III Small + ConvNeXtTiny ensemble | **90.81%** | — | Best result in the study |
| DeiT III Small, 224×224 | 88.99% | 87.29% distilled DeiT-Base at 384×384 | Higher with about a quarter of the parameters |
| ConvNeXtTiny, 224×224 | 88.78% | 83.42% ConvNeXt-Tiny | 5.36 points higher |
| EfficientNetV2B0, 224×224 | 83.38% | 81.35% EfficientNetV2-S | Higher than the larger variant |
| SE-ResNet distilled, 64×64 | 62.48% | 62.40% ResNet-18 distillation | At parity |
| Native ViT, 64×64 | 56.60% transfer, 37.50% scratch | — | Weakest family |

The final round of experiments shows where each family stands.

- **The 224×224 transfer models are close to their limit for this recipe and
  model size.** Two classifier refits added at most 0.14 official points, and
  both picked their first epoch. Lowering the adaptation learning rate to
  `2e-5` was the last step with a large gain. Combining the two strongest
  models added 1.82 points because their errors differ. With these
  backbones, the remaining gains need a different recipe or more capacity.
- **The 64×64 models are near the practical limit of their architectures.**
  The distilled SE-ResNet matches the published ResNet-18 distillation result.
  A second distillation with a stronger teacher scored lower. Distillation
  also lowered the native DeiT-Tiny transfer model. Its training accuracy
  reached only 58% by the end of transfer, a sign of underfitting. The
  scratch native ViT shows the known difficulty of training transformers from
  scratch on small images.
- **Official validation has been used for many comparisons.** All selection
  used development data, but publication decisions compared candidates on
  official validation. Treat the reported figures as optimistic by a few
  tenths of a point. Freeze them as the study's final numbers.

### Future improvements

These experiments were not run. Each one changes the recipe, the model size,
or the scope of the study.

1. **ImageNet-21k DeiT III Small.** `deit3_small_patch16_224.fb_in22k_ft_in1k`
   has the same architecture as the current weights, so `src/deit.py` loads it
   unchanged. Larger-scale pretraining usually transfers better.
2. **Longer and better regularized adaptation.** Both lower-rate runs peaked
   in the last two epochs of an eight-epoch schedule. ConvNeXt reached 97.1%
   training accuracy against 89.1% on development without drop-path or MixUp.
   Try a 16-epoch DeiT III schedule, ConvNeXt `drop_path_rate` of 0.1 with
   light MixUp, and layer-wise learning-rate decay for the transformer.
3. **Larger backbones.** DeiT III Medium with ImageNet-21k weights has
   38.8M parameters, and ConvNeXt-Small is available in Keras. Both need a
   batch size of 16 to 32 on a 12 GB GPU.
4. **Native DeiT-Tiny.** Keep all 12 blocks, raise the peak learning rate to
   about `2e-4`, train for 60 or more epochs, and warm up the distillation
   loss.
5. **Reproducibility.** Move the local campaign runner from
   `logs/optimization/` into tracked code. Version the verified-checkpoint
   record. Save published checkpoints without optimizer state. Repeat the
   leading recipes with additional seeds to measure variance.

## Reproducing the accuracy study

[optimization.yaml](optimization.yaml) contains the model, input, augmentation,
optimizer, and early-stopping settings. Seed 42 defines a 90,000-image training
and 10,000-image development split drawn from the original training set.
`data/tiny-imagenet-dev42/manifest.csv` records 450 training and 50 development
images per class. Training and checkpoint selection use development data.
Official validation has been used for interim audits and publication
comparisons, so the reported figures reflect multiple benchmark comparisons.

The study uses WSL2 on Windows 11 with a 12 GB RTX 3060. Its profiles require a
CUDA-visible GPU, use mixed precision, disable dataset caching, and limit
TensorFlow input-pipeline autotuning memory. Each profile writes to its own
subdirectories of `models/optimization/` and `logs/optimization/`.

```bash
python -m src.splits
python -m src.fine_tune --config optimization.yaml --profile efficientnet
python -m src.train --config optimization.yaml --profile resnet
python -m src.train --config optimization.yaml --profile vit
```

### ConvNeXtTiny

For ConvNeXt, a linear probe trains the classifier on features from the
frozen ImageNet backbone. Use its checkpoint as the starting point for
full adaptation.

```bash
python -m src.linear_probe --config optimization.yaml --profile convnext \
  --output models/optimization/convnext-linear-probe/linear_probe.keras
python -m src.fine_tune --config optimization.yaml --profile convnext --phase p2a \
  --initialize models/optimization/convnext-linear-probe/linear_probe.keras
```

The `convnext-gentle` profile continues full-backbone adaptation from the
best development checkpoint, with a peak learning rate of `2e-5`.

```bash
python -m src.fine_tune --config optimization.yaml --profile convnext-gentle --phase p2a \
  --initialize models/optimization/convnext/convnext_finetuned_best.keras
```

### EfficientNetV2B0

For the matched EfficientNet polish experiment, set `PHASE2A_CHECKPOINT` to
`models/optimization/efficientnet/runs/<run_id>/p2a_best.keras`. Both profiles
start from that file and use the same training budget.

```bash
python -m src.fine_tune --config optimization.yaml --profile efficientnet-clean --phase p2b --initialize "$PHASE2A_CHECKPOINT"
python -m src.fine_tune --config optimization.yaml --profile efficientnet-mixed --phase p2b --initialize "$PHASE2A_CHECKPOINT"
```

The Batch Normalization comparisons start from the same Phase 1 checkpoint.
Set `PHASE1_CHECKPOINT` to
`models/optimization/efficientnet/runs/<run_id>/p1_best.keras`.

```bash
python -m src.fine_tune --config optimization.yaml --profile efficientnet-bn \
  --phase p2a --initialize "$PHASE1_CHECKPOINT"
python -m src.fine_tune --config optimization.yaml --profile efficientnet-gentle \
  --phase p2a --initialize "$PHASE1_CHECKPOINT"
```

The classifier-only follow-up starts from the gentle adaptation checkpoint
and selects the head on the shared development split.

```bash
python -m src.linear_probe --config optimization.yaml --profile efficientnet-gentle-head-refit \
  --initialize models/optimization/efficientnet-gentle/efficientnet_finetuned_best.keras \
  --output models/optimization/efficientnet-gentle-head-refit/efficientnet_finetuned_best.keras
```

With the standard desktop profile configured for the original 100,000-image
training directory and EfficientNetV2B0, the fixed-budget refit starts from
the archived transfer checkpoint and fits its classifier for 11 epochs. The
official validation images are evaluated after fitting.

```bash
python -m src.linear_probe --profile desktop --fixed-epochs --epochs 11 \
  --initialize models/optimization/baselines/checkpoints/efficientnet_finetuned_best.keras \
  --output models/optimization/efficientnet-full-refit/reproduced.keras
```

### DeiT III Small and native ViT

The `vit-deit` profile initializes the Keras transformer from published
weights and first trains a new 200-class head. The conversion was checked
against the matching PyTorch network with a maximum absolute probability
difference of `6.4e-7`. The `vit` profile trains the separate native-resolution
transformer from scratch. [DeiT III Small ImageNet-1K weights](https://huggingface.co/timm/deit3_small_patch16_224.fb_in1k)

```bash
mkdir -p models/optimization/pretrained
curl -fL https://huggingface.co/timm/deit3_small_patch16_224.fb_in1k/resolve/main/model.safetensors \
  -o models/optimization/pretrained/deit3_small_patch16_224_in1k.safetensors
sha256sum models/optimization/pretrained/deit3_small_patch16_224_in1k.safetensors
python -m src.linear_probe --config optimization.yaml --profile vit-deit \
  --output models/optimization/vit-deit-linear-probe/linear_probe.keras
python -m src.train --config optimization.yaml --profile vit-deit \
  --initialize models/optimization/vit-deit-linear-probe/linear_probe.keras
```

The downloaded weights have SHA-256
`bd92e16e57f6c81452ab795c9578bbdd2bd31b6df601964d7df697d5dd8fe974`.

The lower-rate `vit-deit-gentle` profile starts from the best full-backbone
development checkpoint.

```bash
python -m src.train --config optimization.yaml --profile vit-deit-gentle \
  --initialize models/optimization/vit-deit/vit_pretrained_best.keras
```

### Native 64×64 ViT transfer

`vit-native-deit` keeps the scratch ViT's input size, patch size, width,
attention heads, and eight blocks. It initializes from the first eight blocks
of a twelve-block ImageNet-1K DeiT-Tiny checkpoint. The importer adapts 16×16
patch weights to 8×8 with pseudoinverse resizing and interpolates the 14×14
patch-position grid to 8×8 while retaining the class-token position. The
probe fits a new 200-class head, then the same graph fine-tunes at a peak
learning rate of `8e-5`. [DeiT-Tiny weights](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k), [FlexiViT patch resizing](https://arxiv.org/abs/2212.08013)

```bash
curl -fL https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/main/model.safetensors \
  -o models/optimization/pretrained/deit_tiny_patch16_224_in1k.safetensors
python -m src.linear_probe --config optimization.yaml --profile vit-native-deit \
  --output models/optimization/vit-native-deit-linear-probe/linear_probe.keras
python -m src.train --config optimization.yaml --profile vit-native-deit \
  --initialize models/optimization/vit-native-deit-linear-probe/linear_probe.keras
python -m src.linear_probe --config optimization.yaml --profile vit-native-deit-head-refit \
  --initialize models/optimization/vit-native-deit/vit_pretrained_best.keras \
  --output models/optimization/vit-native-deit-head-refit/vit_pretrained_best.keras
python -m src.linear_probe --config optimization.yaml --profile vit-native-deit-full-refit \
  --fixed-epochs --epochs 22 \
  --initialize models/optimization/vit-native-deit/vit_pretrained_best.keras \
  --output models/optimization/vit-native-deit-full-refit/vit_pretrained_best.keras
```

The native classifier refit selected epoch 22 on development. The full-data
refit uses that fixed budget and starts from the same pre-refit head.

The DeiT-Tiny source file has SHA-256
`21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e`.
The adapted 64×64 forward pass matched an independent PyTorch reference
using the same resized embeddings to a maximum probability error of
`4.9e-9`. The exported Keras checkpoint passed a reload check.

The exported model uses ordinary Keras inference at 64×64. The published
checkpoint for this transfer recipe is `models/vit_native_pretrained_best.keras`.

### Classifier refits and distillation

Set `CONVNEXT_CHECKPOINT` and `DEIT_CHECKPOINT` to the same checkpoints that
start the lower-rate branches. Both classifier refits start from the existing
head, freeze the backbone, and try up to 24 epochs at `1e-3`. Development
accuracy chooses between the original and refitted heads. Rerunning a refit
replaces its checkpoint atomically and preserves any previously published alias.

```bash
python -m src.linear_probe --config optimization.yaml --profile convnext-head-refit \
  --initialize "$CONVNEXT_CHECKPOINT" \
  --output models/optimization/convnext-head-refit/convnext_head_refit.keras
python -m src.linear_probe --config optimization.yaml --profile vit-deit-head-refit \
  --initialize "$DEIT_CHECKPOINT" \
  --output models/optimization/vit-deit-head-refit/vit_pretrained_best.keras
```

The development refits selected 9 epochs for ConvNeXt and 2 for DeiT III.
The full-data branches start from those same trained backbones and heads,
use fixed epoch counts, and fit on all 100,000 original training images.
Official validation is scored after fitting. Teacher selection continues to
use checkpoints with valid development scores from the 90,000-image runs.

```bash
python -m src.linear_probe --config optimization.yaml --profile convnext-full-refit \
  --fixed-epochs --epochs 9 --initialize "$CONVNEXT_CHECKPOINT" \
  --output models/optimization/convnext-full-refit/convnext_finetuned_best.keras
python -m src.linear_probe --config optimization.yaml --profile vit-deit-full-refit \
  --fixed-epochs --epochs 2 --initialize "$DEIT_CHECKPOINT" \
  --output models/optimization/vit-deit-full-refit/vit_pretrained_best.keras
```

For knowledge distillation, set `TEACHER_CHECKPOINT` to the best compatible
checkpoint on the same development split and `STUDENT_CHECKPOINT` to the
student checkpoint being refined. To reproduce the first SE-ResNet distillation
run, use `models/convnext_adapted_snapshot_best.keras` as teacher and
`models/optimization/resnet/resnet_scratch_best.keras` as student. The models
see the same augmented image at their respective input sizes. The objective
combines label cross-entropy with temperature-scaled distillation loss.
The saved file contains a standalone student classifier.

```bash
python -m src.train --config optimization.yaml --profile resnet-distilled \
  --teacher "$TEACHER_CHECKPOINT" --initialize "$STUDENT_CHECKPOINT"
```

Use `resnet-distilled-gentle` to repeat distillation from the same scratch
checkpoint with a lower peak learning rate of `2e-4`. Use `vit-distilled` with
`models/optimization/vit/vit_scratch_best.keras` for the native ViT student.

The `vit-native-deit-distilled` profile applies the same objective to the
native ViT after transfer. Set `NATIVE_TRANSFER_CHECKPOINT` to the stronger
development checkpoint from `vit-native-deit` and `vit-native-deit-head-refit`.

```bash
python -m src.train --config optimization.yaml --profile vit-native-deit-distilled \
  --teacher "$TEACHER_CHECKPOINT" \
  --initialize "$NATIVE_TRANSFER_CHECKPOINT"
```

### Lower-rate classifier refits and ensemble

The classifier refits start from the lower-rate checkpoints and use the same
development selection as the earlier refits.

```bash
python -m src.linear_probe --config optimization.yaml --profile convnext-gentle-head-refit \
  --initialize models/optimization/convnext-gentle/convnext_finetuned_best.keras \
  --output models/optimization/convnext-gentle-head-refit/convnext_finetuned_best.keras
python -m src.linear_probe --config optimization.yaml --profile vit-deit-gentle-head-refit \
  --initialize models/optimization/vit-deit-gentle/vit_pretrained_best.keras \
  --output models/optimization/vit-deit-gentle-head-refit/vit_pretrained_best.keras
```

The `convnext-gentle-full-refit` and `vit-deit-gentle-full-refit` profiles
are defined for fixed-epoch refits on all 100,000 training images. They were
not run because the development refits gained less than 0.3 points.

The ConvNeXt profile reads the development split, so the first command
selects the ensemble on development data. The `desktop` profile scores the
chosen ensemble on official validation.

```bash
ENSEMBLE_MEMBERS=(
  --model models/optimization/vit-deit-gentle/vit_pretrained_best.keras
  --model models/optimization/convnext-gentle/convnext_finetuned_best.keras
)
python -m src.ensemble --config optimization.yaml --profile convnext --tta "${ENSEMBLE_MEMBERS[@]}" \
  --output logs/optimization/tier1-ensemble/dev-2m-tta
python -m src.ensemble --profile desktop --tta "${ENSEMBLE_MEMBERS[@]}" \
  --output logs/optimization/official/tier1-ensemble
```

### Monitoring and evaluation

Use `python -m src.evaluation --model "$CHECKPOINT"` to score the final
checkpoint on the official validation set.

| Local path | Contents |
| --- | --- |
| `logs/optimization/verified_checkpoints.csv` | Independently scored checkpoints, archived baselines, and interim snapshots |
| `logs/optimization/<profile>/` | Training logs, epoch histories, plots, and development reports |
| `models/optimization/<profile>/runs/<run_id>/run_config.yaml` | Resolved settings and source checkpoints for a run |
| `logs/optimization/campaign.log` | Stage progress for the local `tmux` campaign |
| `logs/optimization/head-refits.log` | Progress and development scores for the ConvNeXt and DeiT III classifier refits |
| `logs/optimization/gentle-transfer.log` | Progress for the lower-rate ConvNeXt and DeiT III runs |
| `logs/optimization/resnet-gentle-followup.log` | Teacher selection and the final distillation runs |
| `logs/optimization/official.log` | Weight-average trials and official scores for each family's development winner |
| `logs/optimization/official_results.csv` | Final report generated after the queued experiments |
| `logs/optimization/tier1.log` | Ensemble selection, classifier refits, and official scoring for the final round |
| `logs/optimization/tier1-ensemble/` | Development reports and `ensemble.json` for each ensemble candidate |
| `logs/optimization/official/tier1-ensemble/` | Official reports for the published ensemble |

The dataset, checkpoints, local runner, and generated outputs under
`logs/optimization/` are Git-ignored. The commands above reproduce the
individual stages from the project source. The queued campaign finished on
1 December 2026 at 04:08, and the final ensemble round finished at 21:27. A retry skips
profiles with completed checkpoints and logs. Interrupted stages without a
completed result start over.

## Regression tests

```bash
python -m unittest discover -s tests -v
```

All 13 regression tests passed. GPU smoke checks covered
mixed-precision ConvNeXt initialization, classifier probing, and training with
a frozen teacher. An actual distilled checkpoint also reloaded through the
ordinary inference code as a standalone 200-class classifier.

The regression suite covers the development split manifest, validation layout
repair, class and path validation, augmentation precision, checkpoint
publication and archival, preservation of published aliases across refits,
legacy checkpoint loading, experiment CSV compatibility, ViT serialization
and attention rollout, pretrained patch and positional-weight resizing,
ensemble tie handling, and ensemble report export.

## Historical validation results

| Model or phase | Best recorded top-1 |
| --- | ---: |
| EfficientNetV2B0 Phase 2a, 224×224 | 82.22% |
| EfficientNetV2B0 Phase 2b, 224×224 | 81.51% |
| ConvNeXtTiny | 44.05% |
| Scratch ResNet | 31.75% |
| Scratch ViT | 11.34% |

The EfficientNet Phase 2a score was recorded in local TensorBoard artifacts.
The other scores are in the tracked [experiment history](logs/experiment_logs.csv).
These are validation scores from earlier runs.
