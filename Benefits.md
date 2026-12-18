# Why JAX? Benefits by level

A companion to *From NumPy to a model you can serve*. Skim the table, then read the
section for where you are now. Every claim links to the person or organisation who made
it. Checked on 18 December 2026.

| If you are… | The main benefit | Read |
|---|---|---|
| **New to ML** | NumPy you already know, plus gradients for free | [Beginner](#beginner) |
| **Building models already** | Write for one example, run for many; fast without rewriting | [Intermediate](#intermediate) |
| **Working at scale or in research** | Transformations that compose, and a path from laptop to thousands of chips | [Expert](#expert) |

Each level ends with the costs, because no tool is free. The papers are at the end.

---

## Beginner

**You already know most of it.** JAX's documentation shows `jax.numpy` closely mirroring
NumPy, so most NumPy code carries over directly. The main difference is that JAX arrays
can't be changed in place
([Quickstart: How to think in JAX](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html)).
The notebook's NumPy and JAX versions of the model are nearly line for line the same.

**Gradients without the calculus.** In the notebook's NumPy version, you write the
gradients by hand: a few careful lines of calculus for a two-layer network. In the JAX
version, `jax.grad` produces them, and section 4 checks that the two agree. As models
grow, writing gradients by hand goes from tedious to impractical.

**Speed, once you compile the right thing.** On the speaker's laptop, the compiled
training step took 176 ms against 1.53 s for the NumPy loop (see the README results). It
holds beyond toy examples: Anfal Siddiqui (Google Cloud) reports that adding JIT
annotations cut a 500-epoch training run on a Kaggle P100 GPU from 6.25 minutes to 1.8
([A guide to JAX for PyTorch developers](https://cloud.google.com/blog/products/ai-machine-learning/guide-to-jax-for-pytorch-developers)).

**The same code on bigger hardware, free to try.** The code you write on a laptop runs
unchanged on a GPU or TPU. Free TPUs are available in Google Colab (a single TPU v5e) and
Kaggle (8 TPU v5e chips, with a monthly quota), as Maciej Strzelczyk (Google AI) lays out
in [TPU Mythbusting: cost and usage](https://dev.to/googleai/tpu-mythbusting-cost-and-usage-50ch).

**A community near you.** The Deep Learning Indaba uses JAX as the core library for
its hands-on practicals
([Indaba 2024 practicals](https://deeplearningindaba.com/2024/practicals/)). Their past
notebooks are open, for example the
[2022 practicals](https://github.com/deep-learning-indaba/indaba-pracs-2022), which
start with an introduction to ML using JAX.

**The costs at this level**
- **A new habit:** functions must be pure, meaning no hidden state and no changing
  things in place. The JAX team's
  [🔪 Sharp Bits 🔪](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)
  page exists because this trips everyone up at first. So does [JAX.md](JAX.md).
- **Not always faster:** for small, single operations on a CPU, NumPy is often quicker
  ([JAX FAQ](https://docs.jax.dev/en/latest/faq.html)).

---

## Intermediate

**Write it for one example; `vmap` does the batch.** Explaining DeepMind's move to JAX,
David Budden and Matteo Hessel cited exactly this case: applying one function to lots of
data, such as a loss over a batch or per-example gradients
([Using JAX to accelerate our research, December 2020](https://deepmind.google/blog/using-jax-to-accelerate-our-research/)).
Per-example gradients (exercise 7) and training five models at once (exercise 9) each
take one line with `vmap`.

**Your code can look like the maths.** Economist John Stachurski (QuantEcon) tells how he
and the Central Bank of Chile rewrote a model that took 12 hours on a large server. Two
reasons he gives: JAX's functional style let the code mirror the mathematics, and layered
`vmap` replaced nested loops. With the same algorithm, a cheap GPU ran it about a
thousand times faster, after a two-day rewrite
([How JAX makes high-performance economics accessible](https://opensource.googleblog.com/2025/11/how-jax-makes-high-performance-economics-accessible.html),
with Srikanth Kilaru, Google Open Source Blog, November 2025).

**Everything is data, including the optimizer.** The notebook's parameters are a dict.
In exercise 8, Adam's state is just another dict. Because JAX works on any nested
structure of arrays (pytrees), you can save, inspect, batch and differentiate all of it
with the same tools. DeepMind's [Optax](https://deepmind.google/blog/using-jax-to-accelerate-our-research/)
builds optimizers out of composable gradient transformations on the same idea.

**A choice of style, not a single framework.** You can stay with plain JAX, or pick a
library when your models grow:
- [Flax NNX](https://flax.readthedocs.io/en/latest/why.html) (Google): models as regular
  Python objects.
- [Equinox](https://arxiv.org/abs/2111.00254) (Patrick Kidger and Cristian Garcia):
  PyTorch-like classes that are still plain JAX underneath.
- [Keras 3](https://keras.io/keras_3/) (the Keras team): one model definition that runs
  on JAX, TensorFlow or PyTorch.

**A path to devices.** Google's LiteRT documents converting JAX models for mobile
and edge devices ([JAX models with LiteRT](https://ai.google.dev/edge/litert/models/convert_jax)).

**The costs at this level**
- **Recompiling:** every new input shape compiles again, so you'll pad and bucket
  (exercise 5, [JAX.md](JAX.md) pitfall 3).
- **Fewer ready-made models than PyTorch.** Ryan O'Connor (AssemblyAI) gives a fair-minded
  list of reasons not to choose JAX: its experimental status, the care its functional style
  demands, and weaker CPU performance
  ([Why you should (or shouldn't) be using JAX](https://assemblyai.com/blog/why-you-should-or-shouldnt-be-using-jax-in-2023)).
  One point there is now out of date: the
  [installation guide](https://docs.jax.dev/en/latest/installation.html) lists native
  Windows CPU support.

---

## Expert

**Transformations that compose, by design.** JAX began as a tracing JIT compiler for pure
Python and NumPy programs, built on XLA and compatible with Autograd. It supported
forward- and reverse-mode differentiation from the start, and targeted CPUs, GPUs and
TPUs ([Frostig, Johnson & Leary, SysML 2018](https://research.google/pubs/compiling-machine-learning-programs-via-high-level-tracing/)).
The ideas are still being refined: the JAX team's POPL 2023 paper shows that reverse-mode
differentiation splits into three simpler transformations, and gives a clean account of
checkpointing ([Radul, Paszke, Frostig, Johnson & Maclaurin](https://arxiv.org/abs/2204.10923)).

**Proven at the largest scale.** Google's Gemini 1.5 report says training used JAX and
ML Pathways, with XLA's GSPMD partitioner handling parallelisation automatically
([Gemini Team, 2024](https://arxiv.org/abs/2403.05530)). xAI trained Grok-1 on a stack
built on JAX and Rust ([xAI, 2024](https://x.ai/news/grok-os)). Apple's AXLearn, built on
XLA and GSPMD, has trained thousands of models with hundreds of engineers
([Lee, Lan, Gunter, Peebles et al., 2025](https://arxiv.org/abs/2507.05411)).

**A clear path from one chip to many.** *How to Scale Your Model* by Jacob Austin, Sholto
Douglas, Roy Frostig, Anselm Levskaya and colleagues at Google DeepMind explains how TPUs
and GPUs work, and how to choose parallelism that avoids communication bottlenecks. It
includes practical chapters on profiling and programming TPUs in JAX
([free online book](https://jax-ml.github.io/scaling-book)).

**Science, not just neural networks.**
- **Molecular dynamics:** JAX MD makes whole simulations differentiable, so you can
  optimise through entire trajectories and plug neural networks into physics
  ([Schoenholz & Cubuk, NeurIPS 2020](https://arxiv.org/abs/1912.04232)).
- **Protein structure:** DeepMind's open-source AlphaFold is built on JAX
  ([DeepMind, July 2021](https://deepmind.google/blog/enabling-high-accuracy-protein-structure-prediction-at-the-proteome-scale/)).
- **Differential equations:** Zekun Shi and Min Lin (Sea AI Lab) used JAX's Taylor-mode
  differentiation for high-order PDEs, reporting more than 1,000× speed-up and 30× less
  memory than baseline methods. The work won a NeurIPS 2024 Best Paper award
  ([Google Developers Blog, by Srikanth Kilaru, September 2025](https://developers.googleblog.com/en/jax-symbolic-power-unlocks-new-frontiers-in-scientific-computing)).

**Fast research cycles.** DeepMind's engineers write that JAX enabled rapid
experimentation with new algorithms and architectures, and that it underpins many of
their publications ([Budden & Hessel, 2020](https://deepmind.google/blog/using-jax-to-accelerate-our-research/)).
Its ideas have also travelled: PyTorch's `torch.func` describes itself as JAX-like
composable function transforms ([PyTorch docs](https://docs.pytorch.org/docs/stable/func.html)).

**The costs at this level**
- **Debugging compiled code** is harder than debugging eager code. Learn
  `jax.debug.print`, `jax.make_jaxpr` and the profiler early ([JAX.md](JAX.md), part 6).
- **Highly dynamic programs**, where shapes and control flow change on every step, fight
  the compile-once model.
- **The research-project label** means APIs evolve. Pin versions, and read the
  [changelog](https://docs.jax.dev/en/latest/changelog.html) before upgrading.

---

## Papers worth reading

In suggested reading order.

1. **Compiling machine learning programs via high-level tracing.** Roy Frostig, Matthew
   James Johnson, Chris Leary. *SysML 2018.* The original short paper describing JAX.
   [research.google](https://research.google/pubs/compiling-machine-learning-programs-via-high-level-tracing/)

2. **JAX: composable transformations of Python+NumPy programs.** James Bradbury, Roy
   Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George
   Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, Qiao Zhang. *2018.* The
   standard software citation for JAX, so cite this if you publish work that uses it.
   [github.com/jax-ml/jax](https://github.com/jax-ml/jax)

3. **JAX MD: A Framework for Differentiable Physics.** Samuel S. Schoenholz, Ekin D.
   Cubuk. *NeurIPS 2020.* A readable example of what composable transformations unlock
   outside deep learning. [arXiv:1912.04232](https://arxiv.org/abs/1912.04232)

4. **Equinox: neural networks in JAX via callable PyTrees and filtered transformations.**
   Patrick Kidger, Cristian Garcia. *NeurIPS 2021 Differentiable Programming Workshop.*
   Shows how class-based models can live inside JAX's functional world. Short and clear.
   [arXiv:2111.00254](https://arxiv.org/abs/2111.00254)

5. **You Only Linearize Once: Tangents Transpose to Gradients.** Alexey Radul, Adam
   Paszke, Roy Frostig, Matthew J. Johnson, Dougal Maclaurin. *POPL 2023.* How JAX
   thinks about automatic differentiation. For the curious expert.
   [arXiv:2204.10923](https://arxiv.org/abs/2204.10923)

6. **AXLearn: Modular, Hardware-Agnostic Large Model Training.** Mark Lee, Chang Lan, Tom
   Gunter, John Peebles and colleagues at Apple. *2025.* What JAX and XLA look like inside
   a production training system. [arXiv:2507.05411](https://arxiv.org/abs/2507.05411)

---

*Want the questions people ask about all this? See [FAQs.md](FAQs.md). Want to try it?
See [exercises.md](exercises.md).*
