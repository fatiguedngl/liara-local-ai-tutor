# syntax=docker/dockerfile:1
# Build binaries for a Live ISO based on the upstream ggml-org/llama.cpp.
# Build:     docker build --target artifacts -o dist .
# Result:    dist/bin/{llama-server-avx2,llama-server-compat,llama-embedding-avx2,llama-embedding-compat,rag}

FROM debian:trixie-slim AS build

ARG LLAMA_REF=master

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates pkg-config \
      libsqlite3-dev golang-go \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone https://github.com/ggml-org/llama.cpp \
 && git -C llama.cpp checkout ${LLAMA_REF}

# GGML_NATIVE=OFF is required to ensure the build is not tied to the CPU instruction set of the build machine.
# For the Celeron N2815 (Silvermont), we keep only SSE4.2 and disable all AVX/FMA/F16C/BMI2 instructions.
ENV COMMON="-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF"
ENV FLAGS_AVX2="-DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON"
ENV FLAGS_COMPAT="-DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_SSE42=ON"

# Build for modern CPUs
RUN cmake -S llama.cpp -B llama.cpp/b-avx2 $COMMON $FLAGS_AVX2 \
 && cmake --build llama.cpp/b-avx2 -j"$(nproc)" --target llama-server llama-embedding

# Build for older CPUs lacking AVX2 (Intel Celeron N2815 and such, they need SSE4.2 or higher)
RUN cmake -S llama.cpp -B llama.cpp/b-compat $COMMON $FLAGS_COMPAT \
 && cmake --build llama.cpp/b-compat -j"$(nproc)" --target llama-server llama-embedding

# Building a Go RAG runner with embedded sqlite-vec (without AVX instructions in CGO)
COPY rag/ /src/rag/
RUN cd /src/rag && CGO_ENABLED=1 CGO_CFLAGS="-O2 -mtune=generic -mno-avx -mno-avx2" \
    go build -ldflags="-s -w" -o /out/bin/rag .

RUN mkdir -p /out/bin \
 && cp llama.cpp/b-avx2/bin/llama-server        /out/bin/llama-server-avx2 \
 && cp llama.cpp/b-compat/bin/llama-server      /out/bin/llama-server-compat \
 && cp llama.cpp/b-avx2/bin/llama-embedding     /out/bin/llama-embedding-avx2 \
 && cp llama.cpp/b-compat/bin/llama-embedding   /out/bin/llama-embedding-compat

FROM scratch AS artifacts
COPY --from=build /out/ /
