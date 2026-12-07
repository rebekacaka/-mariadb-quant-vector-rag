# Intel Mac: `make search` without PyTorch, 2026-12-07

On the Intel Mac, after `git pull`, `make setup` completed (we did not keep its output), and then
`make search` ran through the `search-light` path and answered a question. On 2026-12-06 the light
search had failed on an Intel Mac ([Mac check](mac-check-2026-12-06.md)).

Terminal output, with the passage text lines and download bars left out:

```
% make search Q="what is a return on investment?"
.venv-sql/bin/python -m pip install -q -r requirements-onnx.txt
.venv-sql/bin/python -m quantrag.search --embedder onnx "what is a return on investment?"
0.287  Alpha (finance) > Introduction
0.297  Stock market > Taxation
0.299  Stock exchange > Mobilizing savings for investment
0.299  Passive management > Investment in passive strategies
0.301  Active management > Introduction
```

This shows that setup and search run there. No measurement was repeated on the Mac.
