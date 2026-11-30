---
theme: default
title: ZTF Microlensing in Fink
info: Searching for gravitational microlensing events in the ZTF 2025 alerts distributed by Fink
colorSchema: light
transition: slide-left
fonts:
  sans: Inter
layout: default
---

# Finding microlensing events in the Fink stream

<div class="grid grid-cols-2 gap-10 mt-8">
<div>

### The signal

- A foreground star magnifies a background source:<br>
  **symmetric, achromatic, single peak**, lasting days to months
- **Rare** events: a few dozen per year visible to ZTF, mostly towards the **Galactic bulge**
- Buried among millions of alerts: **supernovae**, variable stars, AGN

</div>
<div>

### The problem

- Fink's current microlensing score (`mulens`) **misses the real events**:<br>
  every OGLE 2025 event found in our alerts has **`mulens = 0`**
- Fink mostly labels them **"SN candidate"**
- **Goal**: a short list of candidates, **validated on real events**<br>
  (OGLE EWS 2025: 1,528 confirmed microlensing events)

</div>
</div>

---

# What we did

<img src="/pipeline.drawio.svg" class="mx-auto mt-2 h-90" />

<div class="text-sm mt-2 grid grid-cols-3 gap-6">
<div><b>Data</b>: we expected ~50 M alerts and received <b>4.9 M</b> (173 GB of one-row files), compacted to <b>2.2 GB</b></div>
<div><b>MicroLIA</b> retrained on real ZTF cadences and noise: 96% of simulated microlensing events recovered</div>
<div><b>Result</b>: <b>8 candidates</b>, including <b>3 confirmed OGLE events</b> and 5 new ones to check</div>
</div>

---

# Next steps

<div class="grid grid-cols-2 gap-10 mt-6">
<div>

### Short term

- **Check the 5 new candidates**: light curves, OGLE/KMTNet, literature
- **Recover the 4 OGLE events lost** at the fit:<br>
  ZTF only covers the rise or the peak → relaxed criterion for partial light curves
- **Reduce SN → microlensing confusion** (14%):<br>
  more training SNe, g − r colour features, MicroLIA optimisation

</div>
<div>

### Medium term

- **Extend the reference**: KMTNet 2025, Rodriguez et al. 2022 (ZTF 2018–2022)
- **Other years** via Fink Data Transfer
- **Go real-time**: a Fink filter on each night's alerts<br>
  cuts → MicroLIA → Paczyński fit → follow-up list

</div>
</div>
