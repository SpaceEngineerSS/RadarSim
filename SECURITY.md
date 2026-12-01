# Security

## Supported versions

Fixes go into the latest release of the current major version, 5.x.

## Reporting

Please do not open a public issue for something exploitable. Use the private
channel of the repository: **Security → Advisories → Report a vulnerability**.
Say which version and operating system, how to reproduce it and what it lets an
attacker do. I will answer as soon as I can and publish the advisory together
with the fix.

## What RadarSim touches

RadarSim runs locally. It has no accounts, sends no telemetry and opens no
network connection; **Help → Documentation** opens a web page in your browser
and that is all. It reads the scenario and recording files you open and writes
the files you ask it to write, plus its settings and, when recording, files in
the folder you chose.

Scenario files are parsed with YAML's safe loader or as JSON, and the JSON
inside recordings likewise, so opening a file does not run code from it. A
hostile file can still be very large or slow to process. HDF5 recordings are
read with `h5py`; keep it and the other dependencies up to date, and treat
files from unknown sources accordingly.

The desktop builds on the release page are made by the public release workflow
of this repository and are listed with SHA-256 checksums and build provenance
attestations. They are not signed with a Windows or Apple developer
certificate, which is why those systems warn on first start.
