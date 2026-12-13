# Проверки EXP-F4-F6-NLP

`LTR_TEST_LOCAL_ENCODER=1`. Обе ревизии E5 использованы локально через DirectML.

```text
> uv run --locked pytest -q --disable-warnings --basetemp=artifacts/test-features01-archive
........................................................................ [ 57%]
......................................................                   [100%]
126 passed, 14 warnings in 46.53s

> uv run --locked ruff check ltr tests
All checks passed!
```
