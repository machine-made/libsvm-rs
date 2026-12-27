# Security Policy

## Supported versions

Security fixes go into the latest release on crates.io (currently 0.10.x).

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Report it
privately through GitHub instead:
[Security → Report a vulnerability](https://github.com/machine-made/libsvm-rs/security/advisories/new).

Please include:

- the `libsvm-rs` version or commit,
- the model file, problem file, or serde payload that triggers the problem,
- the command or API call you ran, and what happened.

## Scope

The loaders treat model files, problem files, and serde payloads as untrusted
input. [`.oss-scanner/threat_model.md`](.oss-scanner/threat_model.md) lists the
attack surface and how severity is rated.
[`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) lists earlier findings and their fixes.
