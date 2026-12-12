# KINDER

[Paper](https://arxiv.org/abs/2611.00264) · NeurIPS 2026

KINDER is a concept erasure layer for fair representation learning. It maps encoder embeddings into a kernel feature space, estimates directions along which sensitive-group prototypes differ, and projects the embeddings onto the orthogonal complement of those directions. Place it between an encoder and a task head, or fit it to embeddings from a frozen encoder. 

This repository holds the standalone PyTorch layer, and the full experiment code for the paper will also be released here soon.


## Get started

With Python 3.10+ and PyTorch 2.2+ installed, clone the repository and run the examples from its root.

```bash
git clone https://github.com/abtinmU/KINDER.git
cd KINDER
```

Import the layer with `from kinder import KINDER`. To import it from outside the repository, run `python -m pip install .` once from the repository root.

## Examples

### Train a classifier end to end

```python
import torch
from torch import nn

from kinder import KINDER


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(32, 64), nn.ReLU())
        self.kinder = KINDER(
            64, num_groups=2, feature_dim=64, rebuild_every=1, warmup_steps=0
        )
        self.head = nn.Linear(self.kinder.output_dim, 3)

    def forward(self, inputs, groups=None):
        return self.head(self.kinder(self.encoder(inputs), groups))


model = Classifier()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
inputs = torch.randn(32, 32)
groups = torch.arange(32) % 2
targets = torch.randint(0, 3, (32,))

optimizer.zero_grad()
loss = nn.functional.cross_entropy(model(inputs, groups), targets)
loss.backward()
optimizer.step()

model.eval()
with torch.no_grad():
    logits = model(inputs)
```

### Clean embeddings from a frozen encoder

Fit the projector on training embeddings and their group IDs, then apply it to new embeddings.

```python
import torch

from kinder import KINDER

eraser = KINDER(
    input_dim=32,
    num_groups=2,
    feature_dim=64,
    order=3,
    kernel="matern",
    kernel_params={"smoothness": 1.5},
    max_rank=4,
    order_ranks={2: 2, 3: 1},
    rebuild_every=1,
    warmup_steps=0,
    seed=0,
)

train_embeddings = torch.randn(64, 32)
train_groups = torch.arange(64) % 2
new_embeddings = torch.randn(16, 32)

with torch.no_grad():
    eraser(train_embeddings, train_groups)
    eraser.eval()
    cleaned = eraser(new_embeddings)
```

## Configuration

- **Prototype order.** `order=1` uses group means. `order=2` adds full within-group covariance matrices. Each order from 3 onward adds a directional sketch of its central moment. Higher orders contribute directions after residualizing against the selected lower-order subspace. Use `max_rank` or `order_ranks` to cap the number of removed directions. Orders 2 and above store dense matrices, so memory scales quadratically with `feature_dim`.
- **Updates.** In training mode, pass integer group IDs from `0` to `num_groups - 1`. The projector refreshes every `rebuild_every` batches, and its strength ramps over `warmup_steps` updates. Use `eval()` for frozen inference or `update=False` to freeze it during training. Call `rebuild_projector()` to refresh it manually.
- **Groups.** Pass intersectional group IDs as a single vector, or set `num_groups={"attribute_a": 2, "attribute_b": 3}` and pass a dictionary of group vectors for separate prototype banks. Set `num_classes` and supply `labels` during updates to estimate group prototypes within each task class.
- **Outputs.** The layer returns the cleaned tensor. With `return_components=True`, it returns `cleaned`, `nuisance`, `features` (before erasure), and `projection_strength`. Running statistics and random features are saved in the PyTorch `state_dict`. Use the same constructor settings and attribute order when restoring it.

The paper uses RBF features. Additional feature maps are available for other applications.

| `kernel` | Settings |
| --- | --- |
| `rbf` (default) | `length_scale` |
| `laplacian` | `length_scale` with L1 distance |
| `matern` | `length_scale`, `kernel_params={"smoothness": 1.5}` |
| `rational_quadratic` | `length_scale`, `kernel_params={"alpha": 1.0}` |
| `linear` | Identity feature map. `output_dim` equals `input_dim`. |
| `polynomial` | `kernel_params={"degree": 2, "scale": 1.0, "offset": 1.0}` for $(\text{scale}\,x^\top y+\text{offset})^{\text{degree}}$ |

## Citation

If you use KINDER, please cite the paper.

```bibtex
@inproceedings{mogharabin2026kinder,
  title     = {{KINDER}: Kernel-based Independence for Fair Representation Learning via Prototype-space Erasure},
  author    = {Mogharabin, Abtin and Kaplan, Alp Toykan and Cheong, Jiaee and Kalkan, Sinan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.00264}
}
```
