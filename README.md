# ocs-optics-sim

**Will a link close through an optical circuit switch (OCS)?** This tool works it out from published maximum losses.

[Use it in the browser](https://paulofilip3.github.io/ocs-optics-sim/) · Python 3.11+, no dependencies

```bash
pip install -e .
ocs-sim --fibre-km 0.3 --connections 2
```

## What it shows

With 300 m of fibre and two connector pairs (1.14 dB before the switch):

| Module | Channel limit | Loss left for the switch | With a 3 dB maximum-loss switch |
|---|---|---|---|
| 800G-DR4, 1.6T-DR8 | 3.0 dB | 1.86 dB | 1.1 dB over |
| 800G-FR4, DR4-2, DR8-2 | 4.0 dB | 2.86 dB | 0.1 dB over |
| 400G-LR4-10 | 6.3 dB | 5.16 dB | 2.2 dB to spare |

Two commercial 300-port-class switches are specified at 3 dB maximum and about 1.5 dB typical. 500 m optics
therefore close only if every port performs near typical. Switch vendors make the same point; this tool lets you check
your own path.

## Method

`margin = channel limit − fibre − connectors − circulators − switches × switch loss`

- Every module and switch in [`catalog.py`](src/ocs_optics_sim/catalog.py) links to its source document.
- Entries without a published maximum are shown as such, not estimated. Coherent publishes no loss figure for its switch.
- Circulators halve the number of cross-connects and add two passes of loss.

## Limits

- Loss only. It does not model reflections and multipath interference, dispersion, or transmitter and receiver penalties.
- Module values labelled "proposal" come from June 2022 IEEE 802.3df material. Check the current standard.
- It assumes the switch's loss figure includes the switch's own connectors.
- The arithmetic is standard practice, not a new method. The value is having cited worst-case numbers in one place.

## Corrections

If a number is out of date, open an issue with a link to the data sheet. MIT licence.
