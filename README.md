<img width="1280" height="960" alt="photo_5242245247243330355_y" src="https://github.com/user-attachments/assets/64ff04e2-b334-4649-9a08-b2aec60eb687" /># Liara — Offline Sovereign AI Live USB (llama.cpp + sqlite-vec)

> **⚠️ MEDICAL & SAFETY DISCLAIMER:** This project is a technical proof-of-concept built to demonstrate offline RAG and quantized LLM inference on legacy hardware. **Do NOT use this software for real medical emergencies, diagnosis, or treatment.** Always contact professional emergency services.

A bootable, offline-first Debian Live ISO running a 4-bit quantized LLM (`Falcon3-1B-Instruct`) and vector RAG (`sqlite-vec` + `bge-small-en-v1.5`) completely on CPU without internet access or discrete GPUs.

## Architecture & Engineering Decisions
* **Pragmatic Quantization for Legacy CPUs:** While ternary (1.58-bit) kernels require modern vector extensions (AVX2/NEON) to run efficiently, standard 4-bit quantization (`Q4_K` / `IQ4_XS`) on `Falcon3-1B-Instruct` via mainline `llama.cpp` runs reliably with pure SSE4.2 scalar fallbacks on pre-AVX2 processors.
* **Dual-Binary Runtime Dispatch:** At boot, `/etc/profile.d/start-ai.sh` inspects `/proc/cpuinfo` and automatically selects either `*-avx2` binaries (for modern CPUs) or `*-compat` binaries (SSE4.2 only, with AVX/AVX2/FMA/F16C/BMI2 disabled).
* **Zero-Dependency Go Runner:** Single static Go binary with embedded `sqlite-vec` (CGO) communicating with local `llama-server` daemons (`:8080` for generation, `:8081` for embeddings).
* **Hallucination Guardrail:** Enforces a strict cosine distance threshold (`maxDist = 0.55`) and refuses to invoke the LLM if no verified protocol matches the query.

## Repository Structure

```text
├── Dockerfile              # Multi-stage build for AVX2 and legacy SSE4.2 binaries
├── assets/
│   ├── red_cross.db        # Pre-indexed vector database (384-dim float32, cosine metric)
│   └── models/             # Target directory for GGUF weights (excluded from git)
├── live/
│   ├── build-iso.sh        # Debian Trixie live-build configuration and ISO packager
│   └── start-ai.sh         # Boot-time CPU detection and daemon launcher
├── rag/
│   ├── go.mod
│   └── main.go             # CLI RAG orchestrator and live benchmark reporter
└── scripts/
    └── build_db.py         # Text chunker and sqlite-vec database builder
```

## Build Instructions

### 1. Prepare GGUF Models (Host)
Place the quantized LLM (`Falcon3-1B-Instruct` in 2-bit or 4-bit GGUF) and the embedding model (`BAAI/bge-small-en-v1.5` in F16 GGUF) into `assets/models/`:

```bash
mkdir -p assets/models
git clone --depth 1 https://github.com/ggml-org/llama.cpp

# Convert BAAI/bge-small-en-v1.5 to F16 GGUF (~67 MB)
huggingface-cli download BAAI/bge-small-en-v1.5 --local-dir ./bge-hf
python3 llama.cpp/convert_hf_to_gguf.py ./bge-hf \
  --outfile ./assets/models/bge-small-en-v1.5-f16.gguf --outtype f16
rm -rf ./bge-hf

# Download or quantize Falcon3-1B-Instruct (2/4-bit GGUF) into assets/models/
# Ensure the filename matches the model path configured in live/start-ai.sh
```

### 2. Compile Binaries & Build Bootable ISO (Docker)
Run from the repository root inside a Linux environment (or WSL2):

```bash
# Initialize Go module (remove the backslash before $PWD if you are copying it)
docker run --rm -v "\$PWD/rag":/src -w /src golang:1.23-bookworm \
  bash -c "go mod init rag && go mod tidy"

# Compile AVX2 + compat binaries and Go RAG runner into dist/bin/
docker build --target artifacts -o dist .

# Package bootable Debian Trixie Live ISO (~1.4 GB) (remove the backslash before $PWD if you are copying it)
docker run --rm --privileged -v "\$PWD":/work -w /work debian:trixie \
  bash live/build-iso.sh
```

Flash the resulting `sovereign-ai.iso` to a USB drive using `dd`, Rufus (**DD Image mode**), or Ventoy.

## Data Curation & Safety Lessons (The "Tick Removal" Case)
During testing, querying `"how to remove a tick"` initially caused the 1B model to output unsafe folk remedies (vaseline, nail polish, heat). 
* **Root Cause:** Clinical guidelines often describe folk remedies using soft academic hedging (*"weak recommendation / low-certainty evidence"*) rather than explicit prohibitions. Small quantized models cannot reliably parse these subtle caveats and treat listed actions as valid instructions.
* **Mitigation:** Manual domain curation is critical for small offline models. All sections labeled as `weak` or unsupported folk practices must be stripped from the source chunks before vector indexing. In future iterations, domain experts and researchers will audit every knowledge base module prior to packaging.

## Hardware Benchmarks

*Test query: `"i got a laceration, what do i do?"` (2 retrieved chunks, `Falcon3-1B-Instruct-Q4_K_M` + `bge-small-en-v1.5-f16`, 100% CPU-only inference).*

| Metric | Modern Laptop (Ryzen 7 260, Battery) | Mid-Range Laptop (Ryzen 5 3500U) | Legacy Netbook (Intel Celeron N2815) |
| :--- | :--- | :--- | :--- |
| **Instruction Set** | AVX2 / FMA / F16C / BMI2 | AVX2 / FMA / F16C / BMI2 | SSE4.2 only (No AVX/AVX2) |
| **Selected Binaries** | `*-avx2` | `*-avx2` | `*-compat` |
| **Discrete GPU** | None (CPU-only) | None (CPU-only) | None (CPU-only) |
| **Cold Boot to Prompt** | `66.8 s` (`14.3 s` OS + `52.5 s` Models) | `~100 s` | `182.6 s` (`55.0 s` OS + `127.6 s` Models) |
| **Free RAM (Loaded)** | `13,926 MB` (of 16 GB) | `4,612 MB` (of 8 GB) | `3,134 MB` (of 4 GB) |
| **Query Embedding** | `32 ms` (`9–12 ms` warm) | `17–21 ms` | `961 ms` (`820–1026 ms` range) |
| **sqlite-vec Search** | `158.65 ms` cold (`2.33–5.95 ms` warm) | `3.24 ms` (`2.09–2.75 ms` warm) | `9.75 ms` warm (`355.43 ms` cold) |
| **Generation Speed** | `20.09 tok/s` (`9.41–20.09` range) | `26.59 tok/s` (`26.59–26.92` range) | `0.31 tok/s` (`0.30–0.31` range) |

### Benchmark Screenshots

#### Legacy Netbook (Intel Celeron N2815)
<img width="1280" height="960" alt="photo_5242245247243330363_y" src="https://github.com/user-attachments/assets/c29bfa85-2c03-47e3-95ec-fe43ed88b02d" />
<img width="1280" height="960" alt="photo_5242245247243330362_y" src="https://github.com/user-attachments/assets/dd47a591-0320-4a68-9b49-85ed9b5e946e" />

<img width="1280" height="960" alt="photo_5242245247243330361_y" src="https://github.com/user-attachments/assets/7d3e975c-6f39-4b0a-874d-f334c2e94350" />
<img width="1280" height="960" alt="photo_5242245247243330360_y" src="https://github.com/user-attachments/assets/5d5d0874-38b4-4678-a8ce-937bb59d9688" />
<img width="1280" height="960" alt="photo_5242245247243330359_y" src="https://github.com/user-attachments/assets/3459f8e6-16b6-4130-96da-42649d9b6cfd" />
<img width="1280" height="960" alt="photo_5242245247243330358_y" src="https://github.com/user-attachments/assets/1796baba-1433-453f-be64-0f9dcdaf2573" />

<img width="1280" height="960" alt="photo_5242245247243330356_y" src="https://github.com/user-attachments/assets/978b3cc3-c5a0-4bf9-a463-f9703056732b" /><img width="1280" height="960" alt="photo_5242245247243330357_y" src="https://github.com/user-attachments/assets/10bee329-3209-477e-a170-f55e4aad22a6" />


<img width="1280" height="960" alt="photo_5242245247243330354_y" src="https://github.com/user-attachments/assets/56ce7980-7b93-430f-ba73-0142ec59af0d" />

#### Mid-Range Laptop (Ryzen 5 3500U)

<img width="1032" height="774" alt="photo_5222351508484074856_y" src="https://github.com/user-attachments/assets/01b904d8-87b0-4bfe-bb6e-521aa8e1f5ab" />
<img width="1032" height="774" alt="photo_5222351508484074855_y" src="https://github.com/user-attachments/assets/5a93ce32-4ec8-4e86-a6d4-0f9c3af579a8" />
<img width="1032" height="774" alt="photo_5222351508484074854_y" src="https://github.com/user-attachments/assets/bd0c8851-7356-4fdf-aa23-c0785fe839d8" />


#### Modern Laptop (Ryzen 7 260, Battery)

<img width="1280" height="960" alt="photo_5230996337053083813_y" src="https://github.com/user-attachments/assets/2a20d442-cd18-4a74-a297-895a84ad07b0" />
<img width="1280" height="960" alt="photo_5230996337053083814_y" src="https://github.com/user-attachments/assets/fdda6fda-6115-49a1-ad7a-fc2084576a76" />
<img width="1280" height="960" alt="photo_5230996337053083816_y" src="https://github.com/user-attachments/assets/d36da0a4-5982-48ad-883e-fd8977dfcdc9" />
<img width="960" height="1280" alt="photo_5230996337053083815_y" src="https://github.com/user-attachments/assets/e5eaec21-c10e-484d-a407-8e70412b2131" />


## License

This is distributed under the MIT license.
