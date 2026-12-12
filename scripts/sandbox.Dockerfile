# Sandbox image for Rust verification. Build once:
#   docker build -t rust:1-sandbox -f scripts/sandbox.Dockerfile scripts/
FROM rust:1-slim-bookworm

# rust:slim ships rustup without extra components; add clippy so the image
# matches the verifier's optional clippy quality signal (configs run_clippy).
RUN rustup component add clippy

# Smoke check: toolchain present.
RUN cargo --version && rustc --version && cargo clippy --version

# The verifier mounts the project read-only at /work and copies it to a
# tmpfs /tmp for building (cargo needs a writable target/ dir).
# No network is granted at runtime (--network none).
USER nobody