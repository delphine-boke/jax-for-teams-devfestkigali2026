# Frequently asked questions

Questions people are likely to ask after *From NumPy to a model you can serve*, with
short answers and where to read more. Every outside fact links to the person or
organisation who published it. Facts were checked on 18 December 2026. JAX, Gemini and
their prices change often, so follow the links for the current version.

**Jump to:** [The talk's argument](#the-talks-argument) ·
[JAX itself](#jax-itself) · [Hardware and setup](#hardware-and-setup) ·
[After the talk](#after-the-talk)

---

## The talk's argument

### 1. So should we stop using Gemini?

No. The talk argues for using each where it's strongest. Gemini is good at reasoning,
writing and handling text it has never seen. A small model is good at making the same
narrow decision thousands of times a day, cheaply, on hardware you already own. The
notebook's bonus section puts the two together: Gemini plans and writes, and calls the
small model as a tool for the volume work. That's 2 Gemini calls for 5,000 documents
instead of 5,000.

### 2. Isn't the comparison unfair? Gemini understands language, and the small model only counts words.

Partly, yes, and it's worth saying out loud. The small model only knows the words it was
trained on. Give it a headline full of unfamiliar words and it will guess. Gemini will
usually do better on unusual or ambiguous text. The fair claim is narrower: **for a
fixed task with labelled examples, a small model can be accurate enough, and it's
far cheaper and faster.** You have to measure "accurate enough" on your own data.
Exercises 4 and 10 in [exercises.md](exercises.md) do exactly that.

### 3. What about Gemini's Batch Mode? Isn't it half price?

It is, and it changes the numbers, so include it in your comparison. Google's Gemini API
team (Lucia Loher and Vishal Dharmadhikari) introduced Batch Mode in July 2025. You send a
large job and get results back within 24 hours, at half the normal price
([announcement](https://developers.googleblog.com/en/scale-your-ai-workloads-batch-mode-gemini-api/),
[docs](https://ai.google.dev/gemini-api/docs/batch-mode)).

Batch Mode suits nightly jobs where nobody's waiting. It's still priced per token, and
it isn't for answers someone needs right now. Re-run the cost comparison in section 8
of the notebook with half the price and see whether your answer changes.

### 4. Where do the training labels come from, if not from Gemini?

That's the real work in practice. A common pattern:
1. Ask Gemini to label a sample of a few hundred or a few thousand documents.
2. Have people check those labels, especially the ones Gemini was unsure about.
3. Train the small model on the checked labels, then compare it with Gemini on documents neither has seen.

Gemini helps you build the small model, then the small model handles the volume. Check
Gemini's terms for your use case before training on its output.

### 5. Why not just use scikit-learn for this classifier?

For this exact toy problem, you could. A logistic regression on the same hashed word
counts would likely do about as well. The talk uses a tiny model on purpose, so that the
mechanics of `jit`, `vmap` and `grad` are easy to see. JAX starts to earn its place when:
- the model is your own design, not one of a library's ready-made models,
- you need gradients of something unusual, or per-example gradients,
- you want the same code on a GPU or TPU later,
- you need tricks like training many models at once (exercise 9).

### 6. Why not run a small open model like Gemma on the laptop instead?

That's a real middle option. Google DeepMind's Gemma team released a 2-billion-parameter
model aimed at CPU and on-device use
([Gemma technical report](https://arxiv.org/abs/2403.08295)). It understands language far
better than a word-count classifier. It's also far heavier: slower per document and
bigger to ship. And as a text generator, it needs its output checked like Gemini's.

As a rough guide: a task with fixed labels and lots of volume suits a small classifier.
Messy text that needs real understanding, but has to stay on your machine, suits a small
open model. Open-ended reasoning suits Gemini.

### 7. What about privacy? Does Gemini see our documents?

With the small model, your documents never leave your machine. That's one of the
talk's quieter arguments. With Gemini, they're sent to Google. The
[Gemini pricing page](https://ai.google.dev/gemini-api/docs/pricing) states whether your
content is used to improve Google's products: on the free tier it says yes, and on the
paid tier it says no. Check your organisation's data rules before sending anything real,
especially personal or sensitive information.

---

## JAX itself

### 8. What is JAX, in one sentence?

The JAX team describes it as a Python library for array computation and program
transformation, aimed at accelerators, high-performance numerical computing and
large-scale machine learning ([JAX README](https://github.com/jax-ml/jax)). In plain
terms: NumPy, plus functions that compile, batch and differentiate your code. For a
longer explanation, see [JAX.md](JAX.md).

### 9. Is JAX an official Google product? Is it ready for production?

The JAX README calls it a research project rather than an official Google product, and
warns of "sharp edges" ([README](https://github.com/jax-ml/jax)). In practice it runs some
of the largest systems around:
- **Google:** the Gemini 1.5 report says training used JAX and Google's ML Pathways
  ([Gemini Team, 2024](https://arxiv.org/abs/2403.05530)).
- **xAI:** Grok-1 was trained on a custom stack built on JAX and Rust
  ([xAI, March 2024](https://x.ai/news/grok-os)).
- **Apple:** Apple's AXLearn training system is built on XLA, and Apple reports using it
  to train thousands of models across hundreds of engineers
  ([Lee, Lan, Gunter, Peebles et al., 2025](https://arxiv.org/abs/2507.05411)).

So the label is cautious, but large teams rely on it every day.

### 10. JAX or PyTorch: which should I learn?

Both are worth knowing, and the ideas carry over. PyTorch has the larger ecosystem of
ready-made models, tutorials and deployment tools. JAX's distinctive idea, transformations
like `grad` and `vmap` that compose, has spread: PyTorch's own docs describe `torch.func`
as JAX-like composable transforms for PyTorch, and credit JAX for the idea
([PyTorch docs](https://docs.pytorch.org/docs/stable/func.html)).

If you already know PyTorch, Anfal Siddiqui (Google Cloud) wrote a side-by-side guide
that trains the same network in both. It concludes that most of the differences come
down to object-oriented versus functional style
([A guide to JAX for PyTorch developers, January 2025](https://cloud.google.com/blog/products/ai-machine-learning/guide-to-jax-for-pytorch-developers)).

### 11. Is JAX always faster than NumPy?

No. The JAX team's own FAQ is direct about it: for single array operations on a CPU,
NumPy usually wins because each call costs less to start. On a GPU or TPU, or for longer
compiled sequences even on a CPU, JAX usually wins
([JAX FAQ: "Is JAX faster than NumPy?"](https://docs.jax.dev/en/latest/faq.html)).
The JAX benchmarking guide shows both sides with one example: about 30× faster than NumPy
on a GPU for a large input, but about 10× slower for a tiny 10×10 one
([Benchmarking JAX code](https://docs.jax.dev/en/latest/benchmarking.html)).

That's why the notebook compiles the *whole training step*, not individual operations.

### 12. Why does my first call take so long, or why do my timings look impossible?

The first call compiles. Later calls reuse the compiled version. JAX also returns
before the work finishes, so you must wait for it before stopping the clock. Both are
covered in pitfalls 1–3 of [JAX.md](JAX.md), and the notebook's `timeit` handles them for
you.

### 13. Do I need Flax, Equinox or Keras?

Not to start. The talk uses plain dicts of arrays on purpose. When your models grow,
these libraries organise them for you:
- **Flax NNX**, from Google: models as regular Python objects, which PyTorch and Keras
  users will find familiar ([Why Flax NNX?](https://flax.readthedocs.io/en/latest/why.html)).
- **Equinox**, by Patrick Kidger: PyTorch-like classes that are still just JAX pytrees
  ([paper](https://arxiv.org/abs/2111.00254), [docs](https://docs.kidger.site/equinox)).
- **Keras 3**, from the Keras team: one model definition that runs on JAX, TensorFlow or
  PyTorch. At launch, its API for spreading training across devices worked on the JAX
  backend first ([Introducing Keras 3.0](https://keras.io/keras_3/)).

---

## Hardware and setup

### 14. Do I need a GPU?

No. Everything in the talk runs on a laptop CPU. When you want more, there are free options:
- **Google Colab:** a single TPU v5e.
- **Kaggle Notebooks:** 8 TPU v5e chips, limited to 20 hours a month and 9 hours a day.
  Both figures are from Maciej Strzelczyk (Google AI) in
  [TPU Mythbusting: cost and usage](https://dev.to/googleai/tpu-mythbusting-cost-and-usage-50ch).
- **Researchers:** Google's [TPU Research Cloud](https://sites.research.google/trc/about/)
  gives free Cloud TPU access to accepted research projects.

### 15. Does JAX work on Windows and on Mac?

Here's what the official installation guide says
([Installing JAX](https://docs.jax.dev/en/latest/installation.html)):
- **Windows:** CPU works natively, though the CPU section marks it experimental. NVIDIA
  and AMD GPUs are experimental through WSL2. Older articles saying "JAX doesn't run on
  Windows" are out of date.
- **Mac (Apple Silicon):** CPU works. GPU support is unclear: the platform table lists
  Apple GPU as experimental, but the Mac GPU section says to use the CPU install. Apple
  publishes its own experimental [Metal plugin](https://developer.apple.com/metal/jax/).
  For this talk, use the CPU.
- **Linux:** the best-supported platform, with NVIDIA GPUs and Google TPUs.

### 16. Can I put the trained model on a phone?

Yes, with a conversion step. Google's LiteRT (formerly TensorFlow Lite) documents a path
from JAX to `.tflite`, by way of a TensorFlow SavedModel
([JAX models with LiteRT](https://ai.google.dev/edge/litert/models/convert_jax)). For a
model as small as the talk's, the hashing in `featurize` would need to be rewritten on the
phone side, or converted along with the model.

---

## After the talk

### 17. Where should I go next?

- **Start here:** [JAX.md](JAX.md), then [exercises.md](exercises.md).
- **Official JAX docs:** [Quickstart: How to think in JAX](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html),
  then [🔪 The Sharp Bits 🔪](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html).
- **A full course in JAX:** Phillip Lippe's University of Amsterdam deep learning tutorials,
  translated from PyTorch to JAX and Flax
  ([Introduction to JAX+Flax](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/JAX/tutorial2/Introduction_to_JAX.html)).
- **Close to home:** the Deep Learning Indaba's practicals use JAX as their core machine
  learning library ([Indaba 2024 practicals](https://deeplearningindaba.com/2024/practicals/)).
- **When you're ready to scale:** *How to Scale Your Model* by Jacob Austin, Sholto
  Douglas, Roy Frostig, Anselm Levskaya and colleagues at Google DeepMind, free online
  ([jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book)).
- **Why people choose JAX at each level:** [Benefits.md](Benefits.md).
