# Failure recovery


## Policy
- Preserve the failed run record and artifacts.
- Classify: configuration, data, environment, GPU memory, numerical instability, or code.
- Permit at most one automatic retry, only when scientifically valid and allowed by the spec.
- Possible bounded recovery: reduce batch size/use accumulation if allowed; use a smaller smoke configuration; fix obvious environment/path issue; reduce context/sequence size only if scientifically valid.
- Do not silently change scientific settings or interpret a changed run as equivalent.
- If the retry fails, stop and escalate. Do not retry repeatedly or raise model effort automatically.

## Compact escalation report
```text
FAILURE CLASS: config|data|environment|memory|numerical|code
REPRODUCIBLE: yes|no|unknown
FAILED COMMAND: <exact command>
LAST ACTION: <event immediately before failure>
KEY ERROR: <one concise error line>
EVIDENCE: <file and line/record references; no raw log>
ATTEMPTED FIXES: <list>
RECOMMENDED NEXT ACTION: <one action>
```
Claude decides next step using the digest; do not send raw traces unless specifically needed for a narrow follow-up.
