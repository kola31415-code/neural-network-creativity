# H-Net mobile implementation — engineering notes

This branch adds the first independently tested H-Net primitive: dynamic chunk routing, sequence compression, smoothing-based dechunking, and an encoder residual path.

## What is implemented

- Boundary probability from adjacent projected states: p[t] = (1 - cosine(Wq*x[t], Wk*x[t-1])) / 2.
- A mandatory boundary at the first position.
- Hard boundary selection and gathering of boundary states.
- Expansion to the original sequence length using the corresponding chunk state.
- Smoothing recurrence: zBar[t] = p[t] * zHat[t] + (1 - p[t]) * zBar[t-1].
- Residual addition from the encoder representation.
- Shape, finite-value, and projection-matrix validation.

## What is not yet implemented

This is **not yet an end-to-end H-Net language model** and does not replace BPE-RNN training. The existing application still trains and saves the current BPE + recurrent model. The following work is needed before switching the language model:

1. Add a byte-level encoder and decoder.
2. Add the main sequence model over gathered chunk states.
3. Implement the straight-through confidence gradient and chunk-ratio objective.
4. Backpropagate through encoder, router, main network, and decoder together.
5. Add a new model-file format while retaining compatibility with existing .ncr files.
6. Run held-out quality and mobile performance comparisons before making H-Net the default.

The implementation deliberately keeps these boundaries explicit so the app cannot silently label a partially connected model as H-Net.
