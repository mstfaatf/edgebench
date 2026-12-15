# Security policy

## Reporting a vulnerability

Please report security issues privately, not in a public issue. Use GitHub's
private vulnerability reporting: open the
[Security tab](https://github.com/mstfaatf/edgebench/security) of this repository and
choose **Report a vulnerability**.

Include what you found, how to reproduce it and which version or commit it affects.
You will get a reply as soon as the maintainer can read the report; EdgeBench is a
small project maintained by one person, so please allow a few days.

## Scope

EdgeBench is a command-line benchmarking tool and a static results website. It
runs locally, loads ONNX models you give it, and downloads pinned dependencies
(ONNX Runtime and the QNN files) whose SHA-256 hashes it checks. Reports about
how it loads files or libraries, handles untrusted model files or result files,
or about the build, download and release scripts are in scope. Problems in
ONNX Runtime, Qualcomm's QNN libraries or other third-party components should
be reported to their own projects.

## Supported versions

Only the latest release receives fixes.
