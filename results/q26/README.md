# Q26 measurement archive

[French report](../../docs/Q26.fr.md) · [PDF](../../docs/Mistral-5-Flash-Q26.pdf) · [Q26 sources and synthetic clients](../../q26/README.md)

Run `python3 -B tools/q26.py` from the repository root with Python 3.10+. This recalculates the main measurements without GPU access. All CSV files use seconds and decimal points. Text, original session logs, task identifiers, private paths and request content are excluded.

| File | What each row represents |
|---|---|
| [groups.csv](groups.csv) | One client in a group. The shared wall time is repeated. Group throughput is summed output divided by one group time. A blank passed field means unscored. |
| [prefill.csv](prefill.csv) | One uncached engine prefill measurement. Divide the input length by the median of four times per length. |
| [edits.csv](edits.csv) | One synthetic suffix edit. Step zero is the cold load and is excluded from edit statistics. |
| [synthetic.csv](synthetic.csv) | One request per simulated run and profile. Sample numbers index the synthetic scenario. The reference_completed flag selects the original 112 normal positions. The exact column is blank on sustained generation. |
| [reference.csv](reference.csv) | Aggregate paired observations only. DeepSeek raw requests and traces are excluded. The summary rounds timings independently from the per-sample data. |
| [greedy.csv](greedy.csv) | Count of greedy output matches against a no-shared-speculation control. The mixed batch has two deterministic rows. d2, d3 and d4 are draft depths. |
| [controls.json](controls.json) | Rotation, tool timing, short format tests and long modules. The 320-token module trial scores only the start. The separate 3,072-token trial includes a syntax check. |
| [exact.csv](exact.csv) | Individual pass flags for the 12 strict tasks. |

A client measures the first content, reasoning or tool delta after sending its request. Empty role events and SSE comments are excluded. Individual decode rate uses (output tokens − 1) divided by the time from the first useful delta until the end of the stream. First content and group wall time are separate metrics. Stored individual rates have two decimals, group times four. Recalculating aggregates from rounded times can shift the final digit. The report rounds halfway values up.

**Sharing** uses one group per setting on the same Q26 binary. Stage 0 uses a different initial nonce per run. Stage 1 repeats the input and stage 2 edits it. Fork 0 disables cross-slot copying. Fork 1 enables it. Split means different endings, exact means identical prompts. The copy and oracle tests are constrained tasks. An oracle supplies the entire expected answer in advance.

**Agent replay** uses input token lengths from a separate DeepSeek V4.1 Flash 1214 session. Mistral gets synthetic histories with inferred dependencies and compressed arrival intervals. Its output cap is the observed DeepSeek output count. The first three recall runs share an acknowledgement template. The coherent variant repeats the project ID. The neutral variant only gives the ID at the start. In the sustained run, 33 of 114 answers end before the cap. A completed stream does not certify task completion.

**Reference subsets** use 112 normal positions, then 80 pairs with at least 32 output tokens each, including 75 with equal counts. Solo and overlap require the same overlap status on both sides, using 100 ms as the threshold. Two pairs differ in status. DeepSeek uses server first-token timing and Q26 uses client first-content timing. Tokenizers, texts and arrival schedules differ. These are descriptive observations. There is no controlled cross-model speedup estimate.
