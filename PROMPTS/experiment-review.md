# Independent experiment review prompt

Review the proposed/implemented experiment against its spec as an independent reviewer. Use focused delegation to inspect code or evidence if required; avoid raw dumps.

Return only: verdict; scientific validity concerns; leakage/confounding risks; missing controls; whether it answers the specified question; recommended action. For issues, include severity, file/line or artifact, and concise evidence. Do not suggest unrelated experiments. Follow `WORKFLOWS/experiment-review.md`.
