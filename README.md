# From NumPy to a model you can serve

**JAX for teams who cannot rent a cluster.**

**Repo:** [github.com/delphine-boke/jax-for-teams-devfestkigali2026](https://github.com/delphine-boke/jax-for-teams-devfestkigali2026), public from 13 minutes before the talk starts.

(note to self: would change to public since DevFest Kigali 2026).


Gemini is a good agent, but it's an expensive specialist. When a team in Kigali or Nairobi
has to classify documents, rank evidence or label text a few thousand times a day,
the per-call price and the latency stop making sense. A small model on hardware you
already own is the better tool for that job.

**Bonus:** that doesn't mean dropping the agent. Gemini can plan and reason, and when it
needs 5,000 documents labelled, call a small JAX classifier as a tool instead of making
5,000 calls to itself. The documents stay on your machine, and Gemini only sees the summary.

This repo is the notebook behind the talk. You can re-run it on a laptop with no cluster
and no GPU.

## What it covers

| Section | What happens | The point |
|---|---|---|
| 0. Timing | One `timeit` helper that waits for JAX, prints a line and records it | JAX runs asynchronously. If you don't wait for it, you time the launch, not the work |
| 1. Data | Short documents in 5 topics, turned into hashed word counts in plain NumPy | No tokenizer, no download, runs offline |
| 2. Model | A 2-layer neural network whose weights are a plain dict of arrays | No framework tour |
| 3A. NumPy | Train with a Python loop, one example at a time, hand-written gradients | The baseline that crawls |
| 3B. JAX | Write the loss for **one** example; `vmap` batches it, `jit` compiles it | Same math, different speed |
| 4. Check | Assert that the NumPy gradients equal `jax.grad` | Prove it really is the same math |
| 5. Race | Time NumPy vs JAX, with compile time measured separately | What `jit` actually buys you |
| 6. Agent's 5 questions | 5 separate calls vs 1 batched forward pass | What `vmap` buys you at serving time |
| 7. Gemini | The same 5 questions to Gemini, one call each, with latency and token counts | The other side of the comparison, measured, not guessed |
| 8. The one number | Docs per second on your machine vs seconds per Gemini call, plus cost per day and month | When to call Gemini and when to reach for JAX |
| 9. Serve | Save the weights, load them, expose `classify(texts)` with fixed-size batches | That one function serves an HTTP handler or an agent, with no recompiling |
| Bonus (optional): the agent calls the small model | Gemini gets two tools (`label_inbox`, `classify_texts`), calls them, and writes a briefing from the results | 5,000 documents labelled with a couple of Gemini calls, not 5,000. The tool loop is written out by hand |

## Results on my laptop (CPU only, no GPU)

Gemini model: `gemini-3.5-flash-lite`, free tier.

**Training: same math, two speeds**

| Step | Time |
|---|---|
| A. NumPy loop, 3 epochs | 1.53 s |
| B. JAX compile (paid once) | 63.25 ms |
| B. JAX `jit`, 3 epochs | 176.24 ms (about 9× faster) |

Both versions reach the same test accuracy: 0.880.

**The agent's five questions**

| Step | Time |
|---|---|
| Small model, 5 calls | 0.60 ms |
| Small model, 1 batched call | 0.08 ms |
| Gemini, question 1 | 2.40 s |
| Gemini, question 2 | 2.53 s |
| Gemini, question 3 | 4.48 s |
| Gemini, question 4 | 1.68 s |
| Gemini, question 5 | 1.88 s |

**The one number: 5,000 documents a day**

| | Speed | 5,000 docs/day |
|---|---|---|
| Small model | 226,755 docs/s (9,984 docs in 44.03 ms) | 0.02 s, on this laptop |
| Gemini, one call per doc | 2.59 s per call | 216 min, sent one by one |

**Bonus: Gemini calls the small model as a tool**

| | |
|---|---|
| Tools Gemini called | `label_inbox()`, then `classify_texts(...)` for the two headlines |
| Gemini calls | 2 (instead of 5,000 if labelling one by one) |
| Gemini time | 3.59 s |
| Local tool time | 0.11 s |
| Gemini tokens | 697 in, 141 out |

Gemini's briefing: the busiest topic was **health** (1,369 of 5,000 documents), and it
labelled the two headlines correctly (health, transport).

Your numbers will differ, so run it on your own machine. That's the point of the talk.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then paste your Gemini key into .env

git clone https://github.com/delphine-boke/jax-for-teams-devfestkigali2026.git && cd jax-for-teams-devfestkigali2026

```

Then open the notebook one of two ways:

- **VS Code:** install the Python and Jupyter extensions, open `numpy_to_jax_talk.ipynb`,
  and pick the `.venv` interpreter as the kernel (top right). Nothing else to install.
- **Browser:** `pip install jupyterlab`, then `jupyter lab numpy_to_jax_talk.ipynb`.

Run the cells top to bottom. To use one NVIDIA GPU, install `jax[cuda12]` instead of `jax`.
The code doesn't change.

## The Gemini key

- The key lives in `.env`, which is listed in `.gitignore` and never committed.
  `.env.example` shows the format.
- The notebook loads it with `python-dotenv` and only prints whether a key was found,
  never the key itself.
- Get a key from the API Keys page in [Google AI Studio](https://aistudio.google.com).
- If you change `.env`, restart the kernel so the new value is picked up.

**No key, or no wifi?** Section 7 and the bonus replay their last live runs from
`gemini_cache.json` and `agent_cache.json`. Run the notebook once with a key and good wifi
before presenting. Commit both caches so others can re-run the comparison without a key.
They hold labels, tool calls, token counts, latencies and Gemini's answer, but not the key.

**Cost:** fill in `PRICE_IN_PER_M` and `PRICE_OUT_PER_M` in section 8 from the
[Gemini pricing page](https://ai.google.dev/gemini-api/docs/pricing) for the model set in
`GEMINI_MODEL`. Prices change, so check them close to the date you present.

## Bonus: how the agent uses the small model

*Optional, and not part of the main talk. It runs after the summary cell.*

```
you ──task──▶ Gemini ──"label_inbox()"──▶ your laptop: JAX labels 5,000 docs (~0.11 s)
                 ▲                                     │
                 └──── counts per topic + examples ◀───┘
              Gemini writes the briefing
```

- The tools are plain Python functions with type hints and a docstring. The `google-genai`
  SDK turns them into tool definitions for Gemini.
- Automatic function calling is turned off, and the loop is written out by hand: ask Gemini,
  run whichever tools it asks for, send the results back, and repeat until it answers. That
  loop is what an agent framework does for you.
- The cell prints the number of Gemini calls, Gemini's time, local tool time, tokens, and
  (once prices are filled in) the cost of the whole task next to the cost of one Gemini
  call per document.
- `agent_cache.json` stores Gemini's side of the last live run. Without a key or wifi,
  Gemini's side replays from it and the tool still runs live.

## Going further

- **[JAX.md](JAX.md):** JAX in one page. What `jit`, `vmap` and `grad` actually do, and
  15 common pitfalls with fixes. Parts 1–4 are for beginners, parts 5–7 for people who
  already use JAX.
- **[exercises.md](exercises.md):** 14 exercises in three levels, from "run it on your
  machine" to per-example gradients, training five models at once, and serving over HTTP.
  Solutions included, folded away.
- **[FAQs.md](FAQs.md):** 17 questions people ask after this talk, from "should we stop
  using Gemini?" to Windows support and running the model on a phone. Sources linked.
- **[Benefits.md](Benefits.md):** why JAX, at beginner, intermediate and expert level,
  with the costs at each level and six papers worth reading.
- [Slides](https://docs.google.com/presentation/d/1dFcXxnSbGoKALC_nG3BSHPdMy5QZ7iPw/edit?usp=sharing&ouid=108553951922769940889&rtpof=true&sd=true) can be found there.

## Files

```
numpy_to_jax_talk.ipynb   the notebook
README.md                 this file
JAX.md                    JAX concepts and pitfalls
exercises.md              exercises to take the talk further
FAQs.md                   questions people ask, with sources
Benefits.md               why JAX, by experience level, plus papers
requirements.txt          dependencies
.env.example              key template (committed)
.env                      your key (git-ignored, you create it)
gemini_cache.json         last live Gemini run (created by section 7)
agent_cache.json          last live agent run (created by the bonus)
topic_clf.npz             trained weights (created by section 9, git-ignored)
```

That's it.!

[delphine nyaboke](https://delphinenyaboke.dev/).