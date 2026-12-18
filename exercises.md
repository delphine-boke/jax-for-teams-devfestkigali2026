# Exercises

Take the talk further at your own pace. Each exercise builds on `numpy_to_jax_talk.ipynb`.
Run the notebook top to bottom first, then add a new cell at the end for each exercise.

| Level | Exercises | You'll need |
|---|---|---|
| **Warm-up** | 1–4 | The notebook. No JAX experience. |
| **Core JAX** | 5–8 | Parts 1–5 of [JAX.md](JAX.md) |
| **Going further** | 9–14 | Comfortable with JAX, or curious |

Solutions are under each exercise, folded away. Try first, then peek. All solution code was
run against the notebook on CPU, and the results quoted come from that run. Yours will differ.

---

## Warm-up

### 1. Your machine, your numbers *(10 min)*

Run the notebook and copy your summary table into the README results.

- How many times faster is JAX than NumPy on your machine?
- How long would 5,000 documents a day take with Gemini, one call each, compared with the small model?
- Run it again. Which numbers move between runs, and which stay put?

### 2. Make the gap bigger *(10 min)*

In section 2, change the hidden size `H` from 64 to 256. Then, separately, change `D` in
section 1 from `2 ** 12` to `2 ** 14`. Re-run each time.

- Does the NumPy loop or the JAX version slow down more?
- Does accuracy change?

<details><summary>What to look for</summary>

More work per example means the NumPy loop does more one-at-a-time matrix work, while JAX
processes a whole batch per compiled call. Expect the gap to widen, but measure it rather
than trust this. Accuracy may barely move: the made-up data is easy.
</details>

### 3. Break the timer on purpose *(5 min)*

In section 0's `timeit`, replace `jax.block_until_ready(fn(*args, **kwargs))` with
`fn(*args, **kwargs)`. Re-run sections 5 and 6.

- What happens to the JAX numbers?
- Why is this a trap when comparing frameworks?

<details><summary>Answer</summary>

JAX returns before the work finishes (asynchronous dispatch), so you time the launch, not
the work. JAX looks impossibly fast. Put the line back. See pitfall 1 in [JAX.md](JAX.md).
</details>

### 4. Ask Gemini differently *(15 min, needs a key)*

Write 20 headlines of your own, a few per topic, plus some that fit two topics, like
"school bus fares rise". Run them through the small model and Gemini.

- Where do they disagree? Who's right?
- Change `PROMPT` in section 7 (for example, add a definition of each topic). Does agreement change?

The small model only knows the words it was trained on. Gemini knows language. This
exercise shows you exactly where that difference matters.

---

## Core JAX

### 5. Count the compiles, then stop them *(20 min)*

Call `predict` on 1, 2, 3 … 10 documents and count how many times it compiles. Then write a
`predict_bucketed` that pads inputs up to the next power of two (1, 2, 4, 8, 16), and count again.

Hint: `predict._cache_size()` tells you how many compiled versions `predict` has. It's a
private method, fine for learning, not for production. `with jax.log_compiles():` prints
each compile as it happens.

<details><summary>Solution</summary>

```python
before = predict._cache_size()
for n in range(1, 11):
    predict(p_jx, jnp.asarray(X_test[:n]))
print("compiles:", predict._cache_size() - before)

def bucket(n):
    return 1 << (n - 1).bit_length()          # 1, 2, 4, 8, 16, ...

def predict_bucketed(p, X):
    n = len(X)
    Xp = np.pad(X, ((0, bucket(n) - n), (0, 0)))
    return predict(p, jnp.asarray(Xp))[:n]
```

Unpadded, each new size compiles once: up to 10 compiles. (Sizes 1 and 5 were already
compiled in section 6, so you may see 8.) Bucketed, 10 sizes need only 5 shapes, with the
same answers. The notebook's `classify()` goes further and always uses batches of 256, so
it compiles once, ever.
</details>

### 6. A whole epoch in one compiled call *(25 min)*

`jax_train` runs a Python loop that calls the jitted `train_step` once per batch. Use
`jax.lax.scan` to run a whole epoch inside one jitted function.

- Do you get the same weights as `jax_train`?
- Is it faster?

<details><summary>Solution</summary>

```python
@jax.jit
def train_epoch(p, Xb, Yb):
    def step(p, batch):
        xb, yb = batch
        return train_step(p, xb, yb), None     # (new carry, nothing to collect)
    p, _ = jax.lax.scan(step, p, (Xb, Yb))
    return p

Xb = jnp.asarray(Xtr).reshape(-1, BATCH, D)    # (batches, BATCH, D)
Yb = jnp.asarray(ytr).reshape(-1, BATCH)

p = jax.tree_util.tree_map(jnp.asarray, p0)
for _ in range(EPOCHS):
    p = train_epoch(p, Xb, Yb)
print(all(np.allclose(p[k], p_jx[k], atol=1e-5) for k in p))   # True
```

In testing: the same weights, and 193 ms against 293 ms for the Python loop. The gain
comes from removing one Python-to-device round trip per batch. Why not a Python `for`
inside the jitted function? See pitfall 5 in [JAX.md](JAX.md).
</details>

### 7. Per-example gradients: find the confusing documents *(20 min)*

Use `vmap` over `grad` to get one gradient per test document, then rank documents by
gradient size. A large gradient means "this example would push the model hard". Those are
often the confusing or mislabelled ones.

<details><summary>Solution</summary>

```python
per_example_grads = jax.jit(jax.vmap(jax.grad(loss_one), in_axes=(None, 0, 0)))
g = per_example_grads(p_jx, X_test[:64], y_test[:64])     # g["W1"]: (64, 4096, 64)

norms = jnp.sqrt(sum(jnp.sum(leaf.reshape(leaf.shape[0], -1) ** 2, axis=1)
                     for leaf in jax.tree_util.tree_leaves(g)))

for i in np.argsort(-np.asarray(norms))[:3]:
    pred = TOPICS[int(predict(p_jx, X_test[i:i + 1])[0])]
    print(f"{float(norms[i]):.2f}  true={TOPICS[y_test[i]]}  pred={pred}  {docs[N_TRAIN + i]}")
```

In testing, the top two were transport documents that the model called health. Both were
full of words from other topics. That's the made-up noise in `make_doc` showing through.

Memory warning: this stores one full gradient per example. For `W1` that's
64 × 4096 × 64 floats (about 67 MB). Try it with 512 examples and watch your memory.
</details>

### 8. Adam by hand, no optimizer library *(30 min)*

Replace plain gradient descent with Adam, using only `jax.tree_util.tree_map`. Keep the
optimizer state (`m`, `v`, step count) in a dict next to the parameters.

<details><summary>Solution</summary>

```python
tree_map = jax.tree_util.tree_map

def adam_init(p):
    zeros = tree_map(jnp.zeros_like, p)
    return {"m": zeros, "v": zeros, "t": 0}

@jax.jit
def adam_step(p, s, xb, yb, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
    g = jax.grad(batch_loss)(p, xb, yb)
    t = s["t"] + 1
    m = tree_map(lambda m, g: b1 * m + (1 - b1) * g, s["m"], g)
    v = tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, s["v"], g)
    p = tree_map(lambda w, m, v: w - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps),
                 p, m, v)
    return p, {"m": m, "v": v, "t": t}

p = tree_map(jnp.asarray, p0)
s = adam_init(p)
for _ in range(EPOCHS):
    for start in range(0, n_used, BATCH):
        p, s = adam_step(p, s, Xtr[start:start + BATCH], ytr[start:start + BATCH])
print((np.asarray(predict(p, X_test)) == y_test).mean())
```

In testing: 0.92 test accuracy, against 0.88 for plain gradient descent, with the same epochs.
The point: the optimizer state is just another pytree, so JAX handles it with no framework.
</details>

---

## Going further

### 9. Train five models at once with `vmap` *(30 min)*

Initialise five models with different random keys, then `vmap` `train_step` over the
parameters so all five train in the same call. Compare each model's accuracy with the
average of their predictions.

<details><summary>Solution</summary>

```python
def init_jax(key):
    k1, k2 = jax.random.split(key)
    return {"W1": jax.random.normal(k1, (D, H)) * jnp.sqrt(2 / D), "b1": jnp.zeros(H),
            "W2": jax.random.normal(k2, (H, C)) * jnp.sqrt(2 / H), "b2": jnp.zeros(C)}

keys = jax.random.split(jax.random.key(42), 5)
ens = jax.vmap(init_jax)(keys)                      # every leaf gets a leading axis of 5

train_step_ens = jax.jit(jax.vmap(train_step, in_axes=(0, None, None)))   # 5 models, same data
for _ in range(EPOCHS):
    for start in range(0, n_used, BATCH):
        ens = train_step_ens(ens, Xtr[start:start + BATCH], ytr[start:start + BATCH])

def logits(p, X):
    return jax.nn.relu(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]

all_logits = jax.vmap(logits, in_axes=(0, None))(ens, X_test)    # (5, 1000, 5)
print("each:", (np.asarray(all_logits.argmax(-1)) == y_test).mean(axis=1))
print("averaged:", (np.asarray(all_logits.mean(0).argmax(-1)) == y_test).mean())
```

In testing, the five models scored between 0.87 and 0.89, and averaging gave 0.88, so no
gain here. The data is simple and the models make the same mistakes. Try it on harder data
(exercise 10) before you decide ensembles don't help.
</details>

### 10. Your own data *(open-ended)*

Replace the made-up documents with real labelled text, for example a CSV with `text` and
`label` columns from your organisation's work.

- Keep `featurize` as it is at first. How does accuracy compare with the made-up data?
- What's the smallest training set that still beats a coin toss by a lot?
- Run the Gemini comparison (exercise 4) on the same data. Where does the small model fall short?

Don't send personal or sensitive documents to any API, including Gemini's free tier,
without checking your organisation's rules.

### 11. Run it on a GPU *(30 min)*

Open the notebook on a free GPU, for example in Kaggle or Colab. Install `jax[cuda12]`
and re-run without code changes.

- Which numbers improve, and which get worse?
- Change `BATCH` to 16, 64, 256 and 1,024. At what batch size does the GPU clearly beat your laptop?

Small batches often favour the CPU, because launching work on a GPU has a fixed cost.
See pitfall 15 in [JAX.md](JAX.md) if JAX takes all the GPU memory.

### 12. Serve it over HTTP *(20 min)*

Wrap `classify` in a small web API. Install `fastapi` and `uvicorn`, then:

<details><summary>Solution</summary>

```python
# serve.py: run with  uvicorn serve:app
from fastapi import FastAPI
from pydantic import BaseModel
# ...copy TOPICS, D, featurize, predict and load_classifier from the notebook...

classify = load_classifier("topic_clf.npz")
app = FastAPI()

class Docs(BaseModel):
    texts: list[str]

@app.post("/classify")
def classify_endpoint(body: Docs):
    return {"labels": classify(body.texts)}
```

Test it:

```bash
curl -X POST localhost:8000/classify -H "Content-Type: application/json" \
     -d '{"texts": ["nurse shortage at the hospital", "railway to the port reopens"]}'
# {"labels":["health","transport"]}
```

Next: send many small requests at once, for example with a load-testing tool. What happens
to latency? Batching requests that arrive close together is how real model servers keep
latency low.
</details>

### 13. Give the agent a third tool *(20 min, needs a key)*

In the bonus section, add `show_examples(topic: str, n: int) -> list[str]`, which returns
up to `n` labelled documents for one topic. Add it to `TOOLS`, then change `AGENT_TASK` so
Gemini has a reason to look closer, for example "…and quote three documents from the busiest topic."

- Does Gemini call the new tool? How many Gemini calls and tokens does the task take now?
- What happens if the tool's docstring is vague? Gemini reads it to decide when to call the tool.

### 14. Break-even: when is the API the better choice? *(15 min)*

Fill in `PRICE_IN_PER_M` and `PRICE_OUT_PER_M` in section 8 from the Gemini pricing page.
Then work out:

- **API cost per day** = documents per day × average cost per call (section 8 prints this)
- **Small model** = the time and electricity on hardware you already own, plus your time to
  build and maintain it

At what daily volume does the small model pay for the work of building it? And which tasks
should stay with Gemini however many documents there are? Bring your answer to the Q&A or
the community chat.
