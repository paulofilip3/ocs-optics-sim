# Contributing

The most useful contribution is a data sheet: a module or switch with a published **maximum** loss.

1. Add it to `src/ocs_optics_sim/catalog.py` with a public link to the document.
2. Run `ocs-sim --export docs/data/catalog.json` so the web page matches.
3. Run `pytest`.

Please do not add estimated values. Leave a field as `None` if the vendor does not publish it.
