# <Component name>

<!-- Copy this file to <track>/<component>/README.md and replace every <...>. Keep it short.
     Then add the component to its track README (<track>/README.md): a node on the map, with a solid
     arrow from each component it imports and a dashed arrow from each one whose idea it builds on,
     plus one line under Components. If it becomes a track's headline piece, or another track builds
     on it, add it to the map in the root README too. -->

**What it is:** <one or two lines: what this builds and where it's used, e.g. "causal multi-head self-attention, the core of a decoder-only transformer">

**Builds on:** <links to the components it imports (solid arrow on the map) and the ones whose idea it extends (dashed arrow); leave this line out if neither>

**Checked against:** <the reference, e.g. `torch.nn.functional.scaled_dot_product_attention` with the same weights and causal mask, or "the IQL paper's normalized score on hopper-medium">

```bash
uv run pytest <track>/<component>
```

**Result:** <one number, plot or sample output, e.g. "max abs diff 3e-7 vs reference" or a loss curve image>

**Gotcha:** <one bug you hit or detail that surprised you, and why it happens>

**References:** <paper / blog / lecture you learned it from>
