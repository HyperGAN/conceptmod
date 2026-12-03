# Particle LoRA tensor integration

Conceptmod pins ParticleGAN 0.16.0. `ParticleLoRAGenerator` binds sampled
particle codes to explicit low-rank branches on a caller-owned frozen host.
Fresh trainers use the upstream `unified_v17` preset. ParticleGAN's
`GANTrainer` supplies the loss, regularizers, optimizers, prior updates,
and checkpoint arithmetic. [Upstream release](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.16.0)

The caller supplies dimensions and a training budget. The trainer uses raw
generator, critic, and prior weights with weight EMA and served averaging
disabled. ParticleGAN owns its scalar optimizer statistics. Paired-logistic
research games live under `conceptmod.research`.

Regularization runs on **every update**. The recipe requires `reg_every=1`.
Tests compare the recipe with ParticleGAN's `get_recipe("unified_v17", ...)`,
inspect the optimizer groups, and observe the critic penalty on each update.

| Unified v17 setting | Value |
| --- | --- |
| Initial generator / critic / particle-bank learning rates | 0.014 / 0.021 / 0.0406 |
| Optimizer family | `unified_v17_equil` |
| Critic regularizer interval | 1 |
| Training precision profile | `bf16_channels_last` (upstream support rules apply) |
| Weight EMA / served averaging | Disabled / disabled |

These rates come from the stock recipe. Pass a model-specific tuned recipe
explicitly to use its saved settings. Verification covers CPU tensor fixtures.

```python
import torch
from torch import nn
from conceptmod.particle_lora import ParticleLoRAGenerator

# The caller loads/fixes the model and chooses verified projection targets.
host = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 2))
host.requires_grad_(False)
fixed_input = torch.ones(1, 3)
generator = ParticleLoRAGenerator(host, ("0", "2"), fixed_input, rank=8, z_dim=4)
critic = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
trainer = generator.make_trainer(critic, num_particles=128, batch_size=32)
for _ in range(10):
    real_targets = torch.randn(32, 2)  # supply actual targets for this context
    trainer.step(real_targets)
codes, _ = trainer.prior.sample(4)
adapted = generator(codes, strength=1.0)
base = generator(codes, strength=0.0)  # exact frozen-host output
checkpoint = trainer.state_dict()     # model, prior, optimizers, recipe and RNG
```

To resume, reconstruct the same host/generator/critic and use the **saved recipe**:

```python
from particlegan import Recipe

restored = generator.make_trainer(critic, recipe=Recipe.from_dict(checkpoint["recipe"]))
restored.load_state_dict(checkpoint)
```

An explicit `recipe` owns the particle dimensions, batch size and budget; the
factory's dimension/budget keywords are used only when it constructs a fresh
default. The saved latent dimension must match the generator. Explicit upstream
Unified v17, BISPF, EMPF, and RHBI recipes are supported with `ema_decay=0.0`
and `serve_average=0.0`. Recipes enabling weight EMA, averaged serving or a
legacy EMA critic anchor are rejected before trainer construction. The official
zero-decay checkpoint copies mirror raw current weights.

Reconstruct the trainer from its saved recipe. The upstream loader checks the
recipe, schema, execution mode, and optimizer state. A saved ParticleGAN 0.11.0
EMPF CPU fixture reproduced its next update on 0.16.0, including optimizer
state and random streams. Conceptmod 3.1.2 provides the original ParticleGAN
0.11.0 runtime for earlier EMPF runs.
[Conceptmod 3.1.2 release](https://github.com/HyperGAN/conceptmod/releases/tag/v3.1.2)

The host is modified in place and must already be frozen. Adapters remain
FP32; residuals are cast to the host output dtype. One sampled particle code
gates all selected layers coherently. This sampled-code gate differs from the
input-dependent softmax bank attention used by some particle-slider projects.
Changing strength scales the residual;
zero bypasses it exactly. The host and fixed input are included in the full
trainer checkpoint, so it is not a small PEFT export.

This API learns the output distribution **for one fixed input context**. A
multi-input model can be wrapped as a Tensor-to-Tensor module with remaining
arguments bound as buffers. This is not an assertion of conditional training
across changing prompts, E22 routed-row evidence, or token-specific routing.
The caller owns target tensors, output-compatible critic architecture, model
loading, and evaluation. Native image backends are not wired into this API or
qualified by the small CPU tests. CPU tensor integration does not qualify a pretrained model or establish
new image controls.


The host must access layers through its registered module tree. Each invocation
binds its own codes without mutating live-layer routing state or copying frozen
weight tensors. Reentrant and nonreentrant activation-checkpoint recomputation,
nested/concurrent forwards and exact next-update trainer replay have executable
CPU regressions in `tests/test_particle_lora.py`. Replay checks compare the
complete next-step state, including optimizers, formulation records and random
streams, for Unified v17, RHBI, BISPF and EMPF.

Verification results and the two unchanged historical scientific outcome
assertions are recorded in [plan.md](plan.md). Original 2.x measurements remain
in the [historical documentation](https://github.com/HyperGAN/conceptmod/blob/70f0cb2632190388eb4028ef80066558259494fc/docs/particle-lora.md).
