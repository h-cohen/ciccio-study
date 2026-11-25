# third_party

Not tracked (see `.gitignore`). Contents are vendored verbatim; re-create with:

```sh
git clone --depth 1 https://github.com/zqiao11/TSCIL.git third_party/TSCIL
```

| item | value |
|---|---|
| repo | https://github.com/zqiao11/TSCIL |
| paper | Qiao et al., "Class-incremental Learning for Time Series: Benchmark and Evaluation", KDD 2024 (arXiv:2402.12035) |
| commit cloned | `5a8aee410ba29c97a0396f45398f75b929f57249` (2026-04-16) |
| license | Apache-2.0 (see `TSCIL/LICENSE`) |
| data | processed pickles from the Google Drive folder linked in `TSCIL/README.md` ("Setup"), unpacked into `data/processed/` |

Local additions outside the clone: `data/saved/<Dataset>` symlinks to `data/processed/<Dataset>`
(the code expects `./data/saved/...` relative to the working directory).
