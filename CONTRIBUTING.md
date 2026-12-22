# Contributing

```bash
pip install -e ".[dev]"
python -m pytest tests/<family> -q      # while you work
python -m pytest -q                     # everything; needs no GPU, data or network
```

- [Extending](docs/extending.md) explains how the parts fit together and how to add one. Its last section lists what a new
  part in this repository needs.
- Every change comes with tests, and tests of numbers check values, not only shapes.
- The Python snippets in the README, the guide and the extending page are run as tests, from top to bottom. So are the
  examples, which must work on a CPU without data or network.
- To see the documentation as a site: `pip install -e ".[docs]" && mkdocs serve`.
