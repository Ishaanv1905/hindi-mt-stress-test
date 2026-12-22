# hindi-mt-stress-test

Behavioural stress tests and benchmarks for English→Hindi machine translation.

Corpus metrics such as BLEU say little about the errors a Hindi reader actually notices: the
wrong gender for "the doctor… she", तुम to a customer, a dropped number, or an idiom translated
word for word. This project writes those cases as paired tests with automatic pass/fail checks
and measures which translation systems fail where.

> **Status:** work in progress. No results yet.

## Development

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # Windows; use .venv/bin/python elsewhere
.venv/Scripts/python -m pytest
.venv/Scripts/ruff check .
```

## License

MIT, see [LICENSE](LICENSE).
