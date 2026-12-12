# Sandbox image for Rust verification. Build once:
#   docker build -t rust:1-sandbox -f scripts/sandbox.Dockerfile scripts/
FROM rust:1-slim-bookworm

# Pre-warm the cargo registry cache so `cargo test` works offline-ish and
# fast. Exercises are std-only, so this is mostly for clippy/rustup presence.
RUN cargo --version && rustc --version && cargo clippy --version

# The verifier mounts the project read-only at /work and uses tmpfs /tmp.
# No network is granted at runtime (--network none).
USER nobody