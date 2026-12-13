---
name: Device results
about: Share benchmark results from your own Snapdragon device
title: "Results: <device>, <chip>"
labels: results
assignees: ""
---

Results are shared here, not in a pull request: the published data is a tagged,
hashed dataset ([CONTRIBUTING.md](../../CONTRIBUTING.md#sharing-results-from-another-device)).

**Device**

- Device and chip (for example Surface Laptop 7, Snapdragon X Plus / X Elite):
- Memory:
- Windows version and build (`winver`):
- NPU driver version (Device Manager, Neural processors, driver details):
- Power: AC connected, Windows power mode "Best performance" (yes / no):

**Software** (from `edgebench doctor`)

- EdgeBench commit or release:
- ONNX Runtime version:
- QNN execution provider version:
- QAIRT (QNN SDK) version:

**Command used**

```powershell
edgebench suite benchmarks\configs\spot_check.json
```

**Did the suite pass its pre-flight gate?** (see `Publishable` in the suite
summary; say which checks warned or failed if it did not)

**Comparison with the published results** (output of
`scripts\compare_with_published.py`, if you ran it):

**Attached files**

- [ ] result JSON files (`runs\<id>\*.json`, not `*_latest.json`) or the zipped suite directory
- [ ] `suite-manifest.json`
- [ ] each file passes `python scripts\validate_results.py <file>`

**Anything else** (background applications, thermal conditions, a laptop dock):
