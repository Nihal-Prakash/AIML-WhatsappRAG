# RAG Embedding and Retrieval Benchmark

## 1. Executive Summary

Fresh historical-compatible 150-line embedding means were Ollama 5.305 s, C++ sequential 2.663 s, and C++ batch API 1.971 s.

On the current 317-chunk pipeline they were 33.433 s, 42.309 s, and 36.053 s. The current true-batch implementation produced 1.17x speedup (14.79% reduction) versus sequential `embed()` calls.

Source inspection proves the C++ batch API is true model-level batching, not merely a C++ loop over `embed(text)`: it packs up to 8 sequences / 2048 total tokens into each `llama_encode()` submission.

## 2. Environment

| Item | Value |
| --- | --- |
| OS / kernel | Fedora Linux 44 (Workstation Edition) / 7.1.13-200.fc44.x86_64 |
| CPU | Intel(R) Core(TM) i7-14650HX (24 logical CPUs) |
| RAM | 15.31 GiB |
| Python / Ollama package / server | 3.14.7 / 0.6.2 / 0.30.7 |
| Compiler / CMake | gcc (GCC) 16.2.1 20260819 (Red Hat 16.2.1-2) / cmake version 4.3.0 |
| Build / llama.cpp | Release / v0.4.1-40-g7ceed8737 (`7ceed8737fdb4eb09b4760e77bd12d38012de5a8`) |
| pybind11 module | `/home/nihalprakash/Desktop/Code/AIML/RAG/embedder/build/cpp_embedder.cpython-314-x86_64-linux-gnu.so` |

## 3. Model Equivalence

- Local GGUF SHA-256: `74aebb552ea73b271d3b9c709923b4b7633b304fbc897a0498e52a180c3a9da9`.
- Ollama blob digest: `74aebb552ea73b271d3b9c709923b4b7633b304fbc897a0498e52a180c3a9da9`.
- Recomputed Ollama blob SHA-256: `unavailable: service-owned blob path was not readable from this session`.
- Ollama's content-addressed manifest digest matches the locally recomputed GGUF SHA-256: **true**.
- Both report BERT, Q4_K_M, context 512, dimension 768. Ollama CPU was requested using `num_gpu=0` on every embedding request.
- Post-benchmark `ollama ps` verified the embedding model at `100% CPU`: `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest    249324cc2e7a    79 MB    100% CPU     512        9 minutes from now`.
- Custom source calls `llama_encode()` directly. Runtime versions, kernels, and thread defaults remain potentially different.

## 4. Dataset / Chunking Characteristics

The source now has 2000 lines and 206,491 characters. Suite 1 uses the first 150 lines as the recoverable original historical set. Suite 2 uses `ingest_txt(..., max_chars=800, overlap=100)` exactly as `main.py`.

| Suite 2 statistic | Value |
| --- | ---: |
| Chunks | 317 |
| Min chars | 1 |
| Mean chars | 742.268 |
| Median chars | 797.000 |
| Max chars | 800 |

Observed adjacent overlap was 1–99 characters (mean 91.16); all chunk IDs were non-empty and unique. The final 1-character chunk is actual production output and was not altered for the benchmark.

## 5. Methodology

- Three initialization trials and three complete ingestion/embedding/VectorStore trials per applicable case; 30 query and 30 retrieval/search runs.
- `time.perf_counter()` throughout; inclusive `statistics.quantiles(...)[94]` for P95.
- Identical text lists and ordering were supplied to all backends, verified by SHA-256.
- Ollama and custom sequential use one API call per text. Source inspection proves the C++ batch API performs true multi-sequence inference: it packs at most 8 sequences / 2048 total tokens into each `llama_encode()` submission.
- Progress is printed only outside timed sections. Current C++ `embed_batch()` emits no per-item progress output.
- Every backend's vectors were inserted into the same `cpp_embedder.VectorStore`; search was timed separately from embedding.
- Warm-up preceded steady-state query timing. No user typing, chat model, or generation was measured.

### Initialization

| Backend | Trial values | Mean | Median |
| --- | --- | ---: | ---: |
| Ollama cold first-request proxy* | 0.292 s, 0.293 s, 0.297 s | 0.294 s | 0.293 s |
| C++ constructor/load | 0.068 s, 0.064 s, 0.065 s | 0.066 s | 0.065 s |

* Ollama exposes no constructor-equivalent timing; this unload→first embedding proxy includes IPC and one inference.

## 6. Historical 150-Line Results

### Fresh Suite 1 results

| Metric | Ollama | C++ Sequential | C++ Batch API |
| --- | ---: | ---: | ---: |
| Full embedding mean | 5.305 s | 2.663 s | 1.971 s |
| Throughput | 28.27 chunks/s | 56.33 chunks/s | 76.09 chunks/s |
| Effective average/chunk | 35.368 ms | 17.752 ms | 13.142 ms* |
| VectorStore build mean | 1.335 ms | 1.138 ms | 0.995 ms |
| Total preparation mean | 5.307 s | 2.664 s | 1.973 s |
| Mean query embedding | 31.600 ms | 14.563 ms | N/A; same `embed()` path |
| Median query embedding | 31.080 ms | 13.994 ms | N/A; same path |
| P95 query embedding | 35.170 ms | 21.888 ms | N/A; same path |
| Search-only mean | 0.072 ms | 0.074 ms | 0.075 ms |
| End-to-end retrieval mean | 31.827 ms | 13.525 ms | 13.170 ms |
| Dimension | 768 | 768 | 768 |
| Mean norm | 1.000000001 | 1.000000014 | 0.999999997 |

* Batch value is an effective average derived from total batch wall time, not per-item latency.

Individual embedding-call latency (all three database trials pooled):

| Backend | Mean | Median | P95 | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| ollama | 35.367 ms | 35.047 ms | 40.835 ms | 29.433 ms | 44.998 ms |
| custom_sequential | 17.750 ms | 15.437 ms | 31.232 ms | 8.233 ms | 43.933 ms |
| custom_batch | N/A—single batch call only | — | — | — | — |

The batch API reports only total batch time, effective average/chunk, and throughput; no divided value is labeled latency.

Ingestion/read timing: 0.000 s mean. Full preparation includes this plus embedding and VectorStore construction.

## 7. Current Chunked-Pipeline Results

### Fresh Suite 2 results

| Metric | Ollama | C++ Sequential | C++ Batch API |
| --- | ---: | ---: | ---: |
| Full embedding mean | 33.433 s | 42.309 s | 36.053 s |
| Throughput | 9.48 chunks/s | 7.49 chunks/s | 8.79 chunks/s |
| Effective average/chunk | 105.466 ms | 133.467 ms | 113.731 ms* |
| VectorStore build mean | 2.234 ms | 2.144 ms | 1.912 ms |
| Total preparation mean | 33.437 s | 42.313 s | 36.056 s |
| Mean query embedding | 31.600 ms | 14.563 ms | N/A; same `embed()` path |
| Median query embedding | 31.080 ms | 13.994 ms | N/A; same path |
| P95 query embedding | 35.170 ms | 21.888 ms | N/A; same path |
| Search-only mean | 0.143 ms | 0.113 ms | 0.150 ms |
| End-to-end retrieval mean | 32.037 ms | 12.671 ms | 14.481 ms |
| Dimension | 768 | 768 | 768 |
| Mean norm | 1.000000007 | 1.000000010 | 1.000000012 |

* Batch value is an effective average derived from total batch wall time, not per-item latency.

Individual embedding-call latency (all three database trials pooled):

| Backend | Mean | Median | P95 | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| ollama | 105.465 ms | 110.648 ms | 120.236 ms | 25.434 ms | 147.339 ms |
| custom_sequential | 133.465 ms | 140.980 ms | 164.640 ms | 4.780 ms | 198.181 ms |
| custom_batch | N/A—single batch call only | — | — | — | — |

The batch API reports only total batch time, effective average/chunk, and throughput; no divided value is labeled latency.

TxtLoader + Chunker timing: 0.002 s mean.

## 8. Sequential vs embed_batch Comparison

Current texts: sequential custom 42.309 s; C++ batch API 36.053 s; speedup 1.17x; reduction 14.79%.

Historical texts: speedup 1.35x; reduction 25.97%.

Measured fact: these are wall-clock differences between repeated Python `embed()` calls and the current `embed_batch(texts)` implementation.

Important: this revision does not isolate the effect of merely moving the outer loop into C++. The batch path also changes inference shape by packing multiple sequences into each `llama_encode()` call. Therefore the measured speedup cannot be attributed only to fewer pybind11 crossings.

## 9. Query Latency

| Backend | Mean | Median | P95 | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| ollama | 31.600 ms | 31.080 ms | 35.170 ms | 27.008 ms | 36.004 ms |
| custom_sequential | 14.563 ms | 13.994 ms | 21.888 ms | 9.050 ms | 23.026 ms |
| custom_batch | N/A—online query uses the same custom `embed()` path | — | — | — | — |

## 10. VectorStore Search

| Suite / backend | Mean | Median | P95 |
| --- | ---: | ---: | ---: |
| Historical / ollama | 0.072 ms | 0.070 ms | 0.091 ms |
| Historical / custom_sequential | 0.074 ms | 0.072 ms | 0.086 ms |
| Historical / custom_batch | 0.075 ms | 0.072 ms | 0.090 ms |
| Current / ollama | 0.143 ms | 0.142 ms | 0.167 ms |
| Current / custom_sequential | 0.113 ms | 0.109 ms | 0.137 ms |
| Current / custom_batch | 0.150 ms | 0.144 ms | 0.175 ms |

## 11. End-to-End Retrieval

| Suite / backend | Mean | Median | P95 |
| --- | ---: | ---: | ---: |
| Historical / ollama | 31.827 ms | 31.967 ms | 34.055 ms |
| Historical / custom_sequential | 13.525 ms | 11.406 ms | 24.383 ms |
| Historical / custom_batch | 13.170 ms | 11.858 ms | 20.143 ms |
| Current / ollama | 32.037 ms | 32.042 ms | 35.368 ms |
| Current / custom_sequential | 12.671 ms | 11.262 ms | 19.938 ms |
| Current / custom_batch | 14.481 ms | 12.508 ms | 27.977 ms |

## 12. Embedding Correctness

### Historical

| Backend | Dimension | Mean norm | Min norm | Max norm |
| --- | ---: | ---: | ---: | ---: |
| ollama | 768 | 1.000000001 | 0.999999413 | 1.000000672 |
| custom_sequential | 768 | 1.000000014 | 0.999999576 | 1.000000602 |
| custom_batch | 768 | 0.999999997 | 0.999999470 | 1.000000615 |

Pairwise vector similarity:

| Pair | Mean cosine | Min cosine | Max absolute component difference |
| --- | ---: | ---: | ---: |
| ollama_vs_custom_sequential | 0.999764379 | 0.999335537 | 0.00489514287 |
| ollama_vs_custom_batch | 0.999454481 | 0.999054501 | 0.00601481421 |
| custom_sequential_vs_custom_batch | 0.999455634 | 0.999173393 | 0.00549227314 |

### Current

| Backend | Dimension | Mean norm | Min norm | Max norm |
| --- | ---: | ---: | ---: | ---: |
| ollama | 768 | 1.000000007 | 0.999999553 | 1.000000486 |
| custom_sequential | 768 | 1.000000010 | 0.999999292 | 1.000000664 |
| custom_batch | 768 | 1.000000012 | 0.999999390 | 1.000000531 |

Pairwise vector similarity:

| Pair | Mean cosine | Min cosine | Max absolute component difference |
| --- | ---: | ---: | ---: |
| ollama_vs_custom_sequential | 0.999990718 | 0.999540037 | 0.0043028779 |
| ollama_vs_custom_batch | 0.999645586 | 0.998745878 | 0.00545426108 |
| custom_sequential_vs_custom_batch | 0.999648313 | 0.998745878 | 0.00545426097 |

## 13. Retrieval Consistency

### Historical Suite 1

#### How many hours per day do cats sleep?

Ranking classification: `{"custom_sequential_vs_custom_batch": "identical", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 22 | — | — | 0.809723377 | Domestic cats can sleep for a large portion of the day. |
| 2 | 21 | — | — | 0.638773382 | Cats are crepuscular and are often most active around dawn and dusk. |
| 3 | 101 | — | — | 0.610942900 | Cats can hear frequencies higher than those typically heard by humans. |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 22 | — | — | 0.808854222 | Domestic cats can sleep for a large portion of the day. |
| 2 | 21 | — | — | 0.640275717 | Cats are crepuscular and are often most active around dawn and dusk. |
| 3 | 101 | — | — | 0.611763775 | Cats can hear frequencies higher than those typically heard by humans. |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 22 | — | — | 0.811872959 | Domestic cats can sleep for a large portion of the day. |
| 2 | 21 | — | — | 0.644805670 | Cats are crepuscular and are often most active around dawn and dusk. |
| 3 | 101 | — | — | 0.612744212 | Cats can hear frequencies higher than those typically heard by humans. |

#### What foods are poisonous to cats?

Ranking classification: `{"custom_sequential_vs_custom_batch": "identical", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 85 | — | — | 0.756374478 | Onions and garlic can be toxic to cats in sufficient amounts. |
| 2 | 86 | — | — | 0.736850381 | Chocolate can be harmful to cats. |
| 3 | 83 | — | — | 0.673099697 | Acetaminophen is highly toxic to cats. |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 85 | — | — | 0.755750895 | Onions and garlic can be toxic to cats in sufficient amounts. |
| 2 | 86 | — | — | 0.738174498 | Chocolate can be harmful to cats. |
| 3 | 83 | — | — | 0.671641827 | Acetaminophen is highly toxic to cats. |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 85 | — | — | 0.756292701 | Onions and garlic can be toxic to cats in sufficient amounts. |
| 2 | 86 | — | — | 0.738579929 | Chocolate can be harmful to cats. |
| 3 | 83 | — | — | 0.670213997 | Acetaminophen is highly toxic to cats. |

#### What is a group of cats called?

Ranking classification: `{"custom_sequential_vs_custom_batch": "identical", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 131 | — | — | 0.812056780 | A group of cats can be called a clowder. |
| 2 | 26 | — | — | 0.779909909 | The cat family is called Felidae. |
| 3 | 132 | — | — | 0.779221952 | A group of kittens can be called a litter. |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 131 | — | — | 0.811118841 | A group of cats can be called a clowder. |
| 2 | 26 | — | — | 0.780125439 | The cat family is called Felidae. |
| 3 | 132 | — | — | 0.779017448 | A group of kittens can be called a litter. |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 131 | — | — | 0.810733378 | A group of cats can be called a clowder. |
| 2 | 26 | — | — | 0.784617722 | The cat family is called Felidae. |
| 3 | 132 | — | — | 0.775809824 | A group of kittens can be called a litter. |

#### How fast can a cat run?

Ranking classification: `{"custom_sequential_vs_custom_batch": "identical", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 23 | — | — | 0.681635380 | Cats can jump several times their own body height. |
| 2 | 24 | — | — | 0.670876324 | Cats use the flexible spine and powerful hind limbs to accelerate and jump. |
| 3 | 143 | — | — | 0.664719105 | Cats can suffer serious injuries from falls despite their agility. |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 23 | — | — | 0.681832492 | Cats can jump several times their own body height. |
| 2 | 24 | — | — | 0.673243761 | Cats use the flexible spine and powerful hind limbs to accelerate and jump. |
| 3 | 143 | — | — | 0.665024340 | Cats can suffer serious injuries from falls despite their agility. |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 23 | — | — | 0.678151965 | Cats can jump several times their own body height. |
| 2 | 24 | — | — | 0.667623222 | Cats use the flexible spine and powerful hind limbs to accelerate and jump. |
| 3 | 143 | — | — | 0.665237188 | Cats can suffer serious injuries from falls despite their agility. |

#### How long are cats pregnant?

Ranking classification: `{"custom_sequential_vs_custom_batch": "different", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "different"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 135 | — | — | 0.657896519 | A young cat is called a kitten. |
| 2 | 0 | — | — | 0.650544167 | Domestic cats belong to the species Felis catus. |
| 3 | 60 | — | — | 0.646482110 | Cats can be sensitive to sudden changes in their environment. |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 135 | — | — | 0.657399297 | A young cat is called a kitten. |
| 2 | 0 | — | — | 0.654980779 | Domestic cats belong to the species Felis catus. |
| 3 | 130 | — | — | 0.647802949 | The scientific name of the domestic cat is Felis catus. |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 135 | — | — | 0.655774713 | A young cat is called a kitten. |
| 2 | 0 | — | — | 0.651870072 | Domestic cats belong to the species Felis catus. |
| 3 | 60 | — | — | 0.647780597 | Cats can be sensitive to sudden changes in their environment. |

### Current Suite 2

#### How many hours per day do cats sleep?

Ranking classification: `{"custom_sequential_vs_custom_batch": "identical", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 210 | bc134a21feb39e3845b8f5683bb838c77023c146b591e70b7226f1dfd886cac2 | 147222–148014 | 0.651306212 | a rapidly lashing tail can indicate heightened arousal or irritation. An important detail about feline biology is that cats generally have a strong sense of smell. A useful feline fact is that domestic cats can sleep for a large portion of the day. Researchers and veterinarians recognize that free-feeding can contribute to excessive calorie intake in some cats. In practical terms, cats have a third eyelid called the nictitating membrane. An important detail about feline biology is that diet transitions are often made gradually over several days. A useful feline fact is that the cheetah is one of the few cat species whose claws are not fully retractable. When observing Toby near a sunny window, it is relevant that cats may sleep curled tightly to conserve body heat. Researchers and |
| 2 | 129 | 85f42e7f255845cb13fa0872dfc53e1040c4740f94e0e446624f6a807b37e9df | 90447–91243 | 0.622989357 | routines and recognize familiar people. Researchers and veterinarians recognize that persian cats have a long coat and a brachycephalic facial structure. One characteristic of cats is that cats may sleep curled tightly to conserve body heat. When observing Nova when exploring a new room, it is relevant that the black-footed cat is a small wild cat native to southern Africa. For domestic-cat care and behavior, remember that some domestic cats live beyond 20 years. A useful feline fact is that a relaxed cat may lie with its paws tucked under its body in a loaf posture. When observing Oreo under low-light conditions, it is relevant that changes in appetite can be an important sign of illness in cats. An important detail about feline biology is that synthetic feline pheromone products are |
| 3 | 198 | fed6d7452591051fa0ef2f3ca4765f374297b928a04109361f9ab46f9626c074 | 138810–139609 | 0.619402945 | of cats is that cats have seven cervical vertebrae, the same number as most mammals including humans. One characteristic of cats is that a cat tree can provide climbing, scratching, resting, and observation opportunities. When observing Pepper when resting on an elevated perch, it is relevant that panting is less common in cats than in dogs and may indicate stress, heat, or illness. An important detail about feline biology is that cats may sleep curled tightly to conserve body heat. In practical terms, sudden weight loss in a cat warrants veterinary evaluation. When observing Mochi in an indoor environment, it is relevant that cats communicate using vocalizations, scent, posture, and facial expressions. Researchers and veterinarians recognize that meowing is used extensively in cat-human |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 210 | bc134a21feb39e3845b8f5683bb838c77023c146b591e70b7226f1dfd886cac2 | 147222–148014 | 0.650696814 | a rapidly lashing tail can indicate heightened arousal or irritation. An important detail about feline biology is that cats generally have a strong sense of smell. A useful feline fact is that domestic cats can sleep for a large portion of the day. Researchers and veterinarians recognize that free-feeding can contribute to excessive calorie intake in some cats. In practical terms, cats have a third eyelid called the nictitating membrane. An important detail about feline biology is that diet transitions are often made gradually over several days. A useful feline fact is that the cheetah is one of the few cat species whose claws are not fully retractable. When observing Toby near a sunny window, it is relevant that cats may sleep curled tightly to conserve body heat. Researchers and |
| 2 | 129 | 85f42e7f255845cb13fa0872dfc53e1040c4740f94e0e446624f6a807b37e9df | 90447–91243 | 0.622276783 | routines and recognize familiar people. Researchers and veterinarians recognize that persian cats have a long coat and a brachycephalic facial structure. One characteristic of cats is that cats may sleep curled tightly to conserve body heat. When observing Nova when exploring a new room, it is relevant that the black-footed cat is a small wild cat native to southern Africa. For domestic-cat care and behavior, remember that some domestic cats live beyond 20 years. A useful feline fact is that a relaxed cat may lie with its paws tucked under its body in a loaf posture. When observing Oreo under low-light conditions, it is relevant that changes in appetite can be an important sign of illness in cats. An important detail about feline biology is that synthetic feline pheromone products are |
| 3 | 198 | fed6d7452591051fa0ef2f3ca4765f374297b928a04109361f9ab46f9626c074 | 138810–139609 | 0.620130956 | of cats is that cats have seven cervical vertebrae, the same number as most mammals including humans. One characteristic of cats is that a cat tree can provide climbing, scratching, resting, and observation opportunities. When observing Pepper when resting on an elevated perch, it is relevant that panting is less common in cats than in dogs and may indicate stress, heat, or illness. An important detail about feline biology is that cats may sleep curled tightly to conserve body heat. In practical terms, sudden weight loss in a cat warrants veterinary evaluation. When observing Mochi in an indoor environment, it is relevant that cats communicate using vocalizations, scent, posture, and facial expressions. Researchers and veterinarians recognize that meowing is used extensively in cat-human |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 210 | bc134a21feb39e3845b8f5683bb838c77023c146b591e70b7226f1dfd886cac2 | 147222–148014 | 0.652393162 | a rapidly lashing tail can indicate heightened arousal or irritation. An important detail about feline biology is that cats generally have a strong sense of smell. A useful feline fact is that domestic cats can sleep for a large portion of the day. Researchers and veterinarians recognize that free-feeding can contribute to excessive calorie intake in some cats. In practical terms, cats have a third eyelid called the nictitating membrane. An important detail about feline biology is that diet transitions are often made gradually over several days. A useful feline fact is that the cheetah is one of the few cat species whose claws are not fully retractable. When observing Toby near a sunny window, it is relevant that cats may sleep curled tightly to conserve body heat. Researchers and |
| 2 | 129 | 85f42e7f255845cb13fa0872dfc53e1040c4740f94e0e446624f6a807b37e9df | 90447–91243 | 0.620987892 | routines and recognize familiar people. Researchers and veterinarians recognize that persian cats have a long coat and a brachycephalic facial structure. One characteristic of cats is that cats may sleep curled tightly to conserve body heat. When observing Nova when exploring a new room, it is relevant that the black-footed cat is a small wild cat native to southern Africa. For domestic-cat care and behavior, remember that some domestic cats live beyond 20 years. A useful feline fact is that a relaxed cat may lie with its paws tucked under its body in a loaf posture. When observing Oreo under low-light conditions, it is relevant that changes in appetite can be an important sign of illness in cats. An important detail about feline biology is that synthetic feline pheromone products are |
| 3 | 198 | fed6d7452591051fa0ef2f3ca4765f374297b928a04109361f9ab46f9626c074 | 138810–139609 | 0.619490743 | of cats is that cats have seven cervical vertebrae, the same number as most mammals including humans. One characteristic of cats is that a cat tree can provide climbing, scratching, resting, and observation opportunities. When observing Pepper when resting on an elevated perch, it is relevant that panting is less common in cats than in dogs and may indicate stress, heat, or illness. An important detail about feline biology is that cats may sleep curled tightly to conserve body heat. In practical terms, sudden weight loss in a cat warrants veterinary evaluation. When observing Mochi in an indoor environment, it is relevant that cats communicate using vocalizations, scent, posture, and facial expressions. Researchers and veterinarians recognize that meowing is used extensively in cat-human |

#### What foods are poisonous to cats?

Ranking classification: `{"custom_sequential_vs_custom_batch": "identical", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 7 | f3165c8851d8fa1ee022dda52afea947c04377a2bd35dbcd3c88689aa29331a0 | 4902–5696 | 0.731811523 | can help detect health problems early. Vaccination recommendations for cats depend on age, lifestyle, and disease risk. Indoor cats can still benefit from preventive veterinary care. Dental disease is common in adult cats. Brushing a cat's teeth can help reduce dental plaque when tolerated. Cats should not be given human medication unless directed by a veterinarian. Acetaminophen is highly toxic to cats. Lilies in the genera Lilium and Hemerocallis can cause severe kidney injury in cats. Onions and garlic can be toxic to cats in sufficient amounts. Chocolate can be harmful to cats. Ethylene glycol antifreeze is highly toxic to cats. Permethrin-containing dog flea products can be dangerous to cats. Cats should be transported in a secure carrier. Microchipping can help identify a lost |
| 2 | 14 | 0397fd3fa9a08420abf09610315a74b2b6611af38aa36c9161e3c63c442a6fc2 | 9820–10620 | 0.684205770 | cat food is formulated to meet feline nutrient requirements when labeled as complete and balanced. Kittens require more energy and nutrients for growth than adult cats. Senior cats may require dietary adjustments depending on health and body condition. Obesity is a common health problem in pet cats. Body condition scoring is used to assess whether a cat is underweight, ideal, or overweight. Regular play can help support healthy body weight in indoor cats. Free-feeding can contribute to excessive calorie intake in some cats. Cats may develop food preferences based on texture, aroma, and prior experience. Cats can be neophobic about unfamiliar foods. Abrupt diet changes can cause gastrointestinal upset in some cats. Diet transitions are often made gradually over several days. Hairballs form |
| 3 | 233 | 1bd0fb90d0b60fee12ebbfb13599671e89ea0876f8fe9b1227040c29a4f7d486 | 163347–164143 | 0.668557465 | should not replace veterinary evaluation. When observing Jasper during social interaction, it is relevant that onions and garlic can be toxic to cats in sufficient amounts. In practical terms, kittens require more energy and nutrients for growth than adult cats. When observing Leo in a quiet household, it is relevant that cats can distinguish their caregiver's voice from unfamiliar voices. In practical terms, cats usually prefer clean litter boxes. One characteristic of cats is that feline color vision is more limited than typical human color vision. A useful feline fact is that acetaminophen is highly toxic to cats. Researchers and veterinarians recognize that trimming the sharp tips of a cat's claws can reduce accidental scratches. A useful feline fact is that caracals are known for |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 7 | f3165c8851d8fa1ee022dda52afea947c04377a2bd35dbcd3c88689aa29331a0 | 4902–5696 | 0.731811702 | can help detect health problems early. Vaccination recommendations for cats depend on age, lifestyle, and disease risk. Indoor cats can still benefit from preventive veterinary care. Dental disease is common in adult cats. Brushing a cat's teeth can help reduce dental plaque when tolerated. Cats should not be given human medication unless directed by a veterinarian. Acetaminophen is highly toxic to cats. Lilies in the genera Lilium and Hemerocallis can cause severe kidney injury in cats. Onions and garlic can be toxic to cats in sufficient amounts. Chocolate can be harmful to cats. Ethylene glycol antifreeze is highly toxic to cats. Permethrin-containing dog flea products can be dangerous to cats. Cats should be transported in a secure carrier. Microchipping can help identify a lost |
| 2 | 14 | 0397fd3fa9a08420abf09610315a74b2b6611af38aa36c9161e3c63c442a6fc2 | 9820–10620 | 0.684205830 | cat food is formulated to meet feline nutrient requirements when labeled as complete and balanced. Kittens require more energy and nutrients for growth than adult cats. Senior cats may require dietary adjustments depending on health and body condition. Obesity is a common health problem in pet cats. Body condition scoring is used to assess whether a cat is underweight, ideal, or overweight. Regular play can help support healthy body weight in indoor cats. Free-feeding can contribute to excessive calorie intake in some cats. Cats may develop food preferences based on texture, aroma, and prior experience. Cats can be neophobic about unfamiliar foods. Abrupt diet changes can cause gastrointestinal upset in some cats. Diet transitions are often made gradually over several days. Hairballs form |
| 3 | 233 | 1bd0fb90d0b60fee12ebbfb13599671e89ea0876f8fe9b1227040c29a4f7d486 | 163347–164143 | 0.668557525 | should not replace veterinary evaluation. When observing Jasper during social interaction, it is relevant that onions and garlic can be toxic to cats in sufficient amounts. In practical terms, kittens require more energy and nutrients for growth than adult cats. When observing Leo in a quiet household, it is relevant that cats can distinguish their caregiver's voice from unfamiliar voices. In practical terms, cats usually prefer clean litter boxes. One characteristic of cats is that feline color vision is more limited than typical human color vision. A useful feline fact is that acetaminophen is highly toxic to cats. Researchers and veterinarians recognize that trimming the sharp tips of a cat's claws can reduce accidental scratches. A useful feline fact is that caracals are known for |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 7 | f3165c8851d8fa1ee022dda52afea947c04377a2bd35dbcd3c88689aa29331a0 | 4902–5696 | 0.731664896 | can help detect health problems early. Vaccination recommendations for cats depend on age, lifestyle, and disease risk. Indoor cats can still benefit from preventive veterinary care. Dental disease is common in adult cats. Brushing a cat's teeth can help reduce dental plaque when tolerated. Cats should not be given human medication unless directed by a veterinarian. Acetaminophen is highly toxic to cats. Lilies in the genera Lilium and Hemerocallis can cause severe kidney injury in cats. Onions and garlic can be toxic to cats in sufficient amounts. Chocolate can be harmful to cats. Ethylene glycol antifreeze is highly toxic to cats. Permethrin-containing dog flea products can be dangerous to cats. Cats should be transported in a secure carrier. Microchipping can help identify a lost |
| 2 | 14 | 0397fd3fa9a08420abf09610315a74b2b6611af38aa36c9161e3c63c442a6fc2 | 9820–10620 | 0.685190737 | cat food is formulated to meet feline nutrient requirements when labeled as complete and balanced. Kittens require more energy and nutrients for growth than adult cats. Senior cats may require dietary adjustments depending on health and body condition. Obesity is a common health problem in pet cats. Body condition scoring is used to assess whether a cat is underweight, ideal, or overweight. Regular play can help support healthy body weight in indoor cats. Free-feeding can contribute to excessive calorie intake in some cats. Cats may develop food preferences based on texture, aroma, and prior experience. Cats can be neophobic about unfamiliar foods. Abrupt diet changes can cause gastrointestinal upset in some cats. Diet transitions are often made gradually over several days. Hairballs form |
| 3 | 233 | 1bd0fb90d0b60fee12ebbfb13599671e89ea0876f8fe9b1227040c29a4f7d486 | 163347–164143 | 0.668775260 | should not replace veterinary evaluation. When observing Jasper during social interaction, it is relevant that onions and garlic can be toxic to cats in sufficient amounts. In practical terms, kittens require more energy and nutrients for growth than adult cats. When observing Leo in a quiet household, it is relevant that cats can distinguish their caregiver's voice from unfamiliar voices. In practical terms, cats usually prefer clean litter boxes. One characteristic of cats is that feline color vision is more limited than typical human color vision. A useful feline fact is that acetaminophen is highly toxic to cats. Researchers and veterinarians recognize that trimming the sharp tips of a cat's claws can reduce accidental scratches. A useful feline fact is that caracals are known for |

#### What is a group of cats called?

Ranking classification: `{"custom_sequential_vs_custom_batch": "identical", "ollama_vs_custom_batch": "identical", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 12 | c457d4557db6474856b8ac932754e050602be456abf676d67722957c20eb3ac0 | 8424–9220 | 0.728242517 | of the domestic cat is Felis catus. A group of cats can be called a clowder. A group of kittens can be called a litter. A male cat is sometimes called a tom. A female breeding cat is sometimes called a queen. A young cat is called a kitten. Cats have seven cervical vertebrae, the same number as most mammals including humans. The feline shoulder blade is attached to the body largely by muscles rather than a rigid bony joint. A cat's clavicle is small and does not form the same rigid shoulder connection seen in humans. The flexible feline shoulder girdle contributes to agility. Cats use a righting reflex to orient themselves during a fall. The righting reflex develops in kittens during early life. A righting reflex does not make falls safe for cats. Cats can suffer serious injuries from |
| 2 | 60 | 4332f1c89fa3537a496939a2e24d3a2e3526b7cd882bf0bee9a6dd3560f04848 | 42091–42889 | 0.701321781 | unfamiliar cats. In practical terms, cats are not completely color-blind. In practical terms, tail-base sensitivity varies among individual cats. In practical terms, the nictitating membrane helps protect and lubricate the eye. In practical terms, a collar with identification can help return an escaped cat when used safely. For domestic-cat care and behavior, remember that cats can distinguish their caregiver's voice from unfamiliar voices. In practical terms, lions are the only wild cats that routinely live in large social groups called prides. A useful feline fact is that cats move each side of the body in coordinated patterns while walking and running. An important detail about feline biology is that cats have two lungs divided into multiple lobes. For domestic-cat care and behavior, |
| 3 | 273 | 5b715dd7a666e2959b3e8f20d8be34ef7fbdc59c80431208ec110f6c4f4e019d | 191393–192188 | 0.697443604 | be fed raw meat if reducing pathogen exposure is a priority. When observing Toby in a multi-cat home, it is relevant that cats use their claws for climbing, gripping, defense, and prey capture. For domestic-cat care and behavior, remember that purring can occur when a cat is relaxed, stressed, injured, or seeking contact. A useful feline fact is that a young cat is called a kitten. A useful feline fact is that yowling can occur in reproductive, territorial, medical, or distress contexts. One characteristic of cats is that head bunting is a common affiliative behavior among friendly cats. When observing Mochi in a multi-cat home, it is relevant that fishing cats are capable swimmers. Researchers and veterinarians recognize that secure outdoor enclosures are sometimes called catios. An |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 12 | c457d4557db6474856b8ac932754e050602be456abf676d67722957c20eb3ac0 | 8424–9220 | 0.728242159 | of the domestic cat is Felis catus. A group of cats can be called a clowder. A group of kittens can be called a litter. A male cat is sometimes called a tom. A female breeding cat is sometimes called a queen. A young cat is called a kitten. Cats have seven cervical vertebrae, the same number as most mammals including humans. The feline shoulder blade is attached to the body largely by muscles rather than a rigid bony joint. A cat's clavicle is small and does not form the same rigid shoulder connection seen in humans. The flexible feline shoulder girdle contributes to agility. Cats use a righting reflex to orient themselves during a fall. The righting reflex develops in kittens during early life. A righting reflex does not make falls safe for cats. Cats can suffer serious injuries from |
| 2 | 60 | 4332f1c89fa3537a496939a2e24d3a2e3526b7cd882bf0bee9a6dd3560f04848 | 42091–42889 | 0.701321542 | unfamiliar cats. In practical terms, cats are not completely color-blind. In practical terms, tail-base sensitivity varies among individual cats. In practical terms, the nictitating membrane helps protect and lubricate the eye. In practical terms, a collar with identification can help return an escaped cat when used safely. For domestic-cat care and behavior, remember that cats can distinguish their caregiver's voice from unfamiliar voices. In practical terms, lions are the only wild cats that routinely live in large social groups called prides. A useful feline fact is that cats move each side of the body in coordinated patterns while walking and running. An important detail about feline biology is that cats have two lungs divided into multiple lobes. For domestic-cat care and behavior, |
| 3 | 273 | 5b715dd7a666e2959b3e8f20d8be34ef7fbdc59c80431208ec110f6c4f4e019d | 191393–192188 | 0.697443545 | be fed raw meat if reducing pathogen exposure is a priority. When observing Toby in a multi-cat home, it is relevant that cats use their claws for climbing, gripping, defense, and prey capture. For domestic-cat care and behavior, remember that purring can occur when a cat is relaxed, stressed, injured, or seeking contact. A useful feline fact is that a young cat is called a kitten. A useful feline fact is that yowling can occur in reproductive, territorial, medical, or distress contexts. One characteristic of cats is that head bunting is a common affiliative behavior among friendly cats. When observing Mochi in a multi-cat home, it is relevant that fishing cats are capable swimmers. Researchers and veterinarians recognize that secure outdoor enclosures are sometimes called catios. An |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 12 | c457d4557db6474856b8ac932754e050602be456abf676d67722957c20eb3ac0 | 8424–9220 | 0.731523275 | of the domestic cat is Felis catus. A group of cats can be called a clowder. A group of kittens can be called a litter. A male cat is sometimes called a tom. A female breeding cat is sometimes called a queen. A young cat is called a kitten. Cats have seven cervical vertebrae, the same number as most mammals including humans. The feline shoulder blade is attached to the body largely by muscles rather than a rigid bony joint. A cat's clavicle is small and does not form the same rigid shoulder connection seen in humans. The flexible feline shoulder girdle contributes to agility. Cats use a righting reflex to orient themselves during a fall. The righting reflex develops in kittens during early life. A righting reflex does not make falls safe for cats. Cats can suffer serious injuries from |
| 2 | 60 | 4332f1c89fa3537a496939a2e24d3a2e3526b7cd882bf0bee9a6dd3560f04848 | 42091–42889 | 0.701229155 | unfamiliar cats. In practical terms, cats are not completely color-blind. In practical terms, tail-base sensitivity varies among individual cats. In practical terms, the nictitating membrane helps protect and lubricate the eye. In practical terms, a collar with identification can help return an escaped cat when used safely. For domestic-cat care and behavior, remember that cats can distinguish their caregiver's voice from unfamiliar voices. In practical terms, lions are the only wild cats that routinely live in large social groups called prides. A useful feline fact is that cats move each side of the body in coordinated patterns while walking and running. An important detail about feline biology is that cats have two lungs divided into multiple lobes. For domestic-cat care and behavior, |
| 3 | 273 | 5b715dd7a666e2959b3e8f20d8be34ef7fbdc59c80431208ec110f6c4f4e019d | 191393–192188 | 0.699488878 | be fed raw meat if reducing pathogen exposure is a priority. When observing Toby in a multi-cat home, it is relevant that cats use their claws for climbing, gripping, defense, and prey capture. For domestic-cat care and behavior, remember that purring can occur when a cat is relaxed, stressed, injured, or seeking contact. A useful feline fact is that a young cat is called a kitten. A useful feline fact is that yowling can occur in reproductive, territorial, medical, or distress contexts. One characteristic of cats is that head bunting is a common affiliative behavior among friendly cats. When observing Mochi in a multi-cat home, it is relevant that fishing cats are capable swimmers. Researchers and veterinarians recognize that secure outdoor enclosures are sometimes called catios. An |

#### How fast can a cat run?

Ranking classification: `{"custom_sequential_vs_custom_batch": "same members/different order", "ollama_vs_custom_batch": "same members/different order", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 2 | 5108f90c066e53004e8f61ab58078ac391c1f6c415c3f95d17ed2b277df7d2f8 | 1409–2205 | 0.632459700 | for a large portion of the day. Cats can jump several times their own body height. Cats use the flexible spine and powerful hind limbs to accelerate and jump. Cats generally walk on their toes, a posture known as digitigrade locomotion. The cat family is called Felidae. Lions are the only wild cats that routinely live in large social groups called prides. Tigers are the largest living cat species by average body mass. The rusty-spotted cat is among the smallest wild cat species. The black-footed cat is a small wild cat native to southern Africa. Snow leopards are adapted to cold mountainous environments in Central and South Asia. Snow leopards have long thick tails that help with balance and insulation. Clouded leopards have proportionally large canine teeth. Jaguars are native to the |
| 2 | 141 | 49948b6d00e8fbbf669b9443778bb7784fea795ae7fb80d9578857de2665ad5a | 98855–99655 | 0.628857136 | observing Simba when resting on an elevated perch, it is relevant that resource distribution is important in multi-cat households. In practical terms, a typical feline pregnancy is about 63 to 65 days. A useful feline fact is that play behavior in kittens helps develop coordination and hunting skills. One characteristic of cats is that cats groom themselves by licking their fur with a rough tongue. An important detail about feline biology is that cats can suffer serious injuries from falls despite their agility. One characteristic of cats is that cats can suffer serious injuries from falls despite their agility. Researchers and veterinarians recognize that cats have excellent sensitivity to small movements. One characteristic of cats is that the tapetum lucidum helps cats see in low-light |
| 3 | 77 | 72aa1eb2e6deaff078b8bc3ddc9d664e3207b27d621bb99dc931e91dab946918 | 53985–54784 | 0.627316833 | in a multi-cat home, it is relevant that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that a cat's preferred resting place can change with temperature and household activity. In practical terms, indoor-only cats often avoid several hazards associated with unrestricted outdoor roaming. Researchers and veterinarians recognize that play fighting between kittens helps develop social and motor skills. When observing Nala under low-light conditions, it is relevant that breed tendencies do not predict every individual cat's behavior. Researchers and veterinarians recognize that a righting reflex does not make falls safe for cats. In practical terms, itching in cats can be caused by fleas, allergies, parasites, or infection. For domestic-cat care and behavior, |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 2 | 5108f90c066e53004e8f61ab58078ac391c1f6c415c3f95d17ed2b277df7d2f8 | 1409–2205 | 0.633457482 | for a large portion of the day. Cats can jump several times their own body height. Cats use the flexible spine and powerful hind limbs to accelerate and jump. Cats generally walk on their toes, a posture known as digitigrade locomotion. The cat family is called Felidae. Lions are the only wild cats that routinely live in large social groups called prides. Tigers are the largest living cat species by average body mass. The rusty-spotted cat is among the smallest wild cat species. The black-footed cat is a small wild cat native to southern Africa. Snow leopards are adapted to cold mountainous environments in Central and South Asia. Snow leopards have long thick tails that help with balance and insulation. Clouded leopards have proportionally large canine teeth. Jaguars are native to the |
| 2 | 141 | 49948b6d00e8fbbf669b9443778bb7784fea795ae7fb80d9578857de2665ad5a | 98855–99655 | 0.628902078 | observing Simba when resting on an elevated perch, it is relevant that resource distribution is important in multi-cat households. In practical terms, a typical feline pregnancy is about 63 to 65 days. A useful feline fact is that play behavior in kittens helps develop coordination and hunting skills. One characteristic of cats is that cats groom themselves by licking their fur with a rough tongue. An important detail about feline biology is that cats can suffer serious injuries from falls despite their agility. One characteristic of cats is that cats can suffer serious injuries from falls despite their agility. Researchers and veterinarians recognize that cats have excellent sensitivity to small movements. One characteristic of cats is that the tapetum lucidum helps cats see in low-light |
| 3 | 77 | 72aa1eb2e6deaff078b8bc3ddc9d664e3207b27d621bb99dc931e91dab946918 | 53985–54784 | 0.627193093 | in a multi-cat home, it is relevant that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that a cat's preferred resting place can change with temperature and household activity. In practical terms, indoor-only cats often avoid several hazards associated with unrestricted outdoor roaming. Researchers and veterinarians recognize that play fighting between kittens helps develop social and motor skills. When observing Nala under low-light conditions, it is relevant that breed tendencies do not predict every individual cat's behavior. Researchers and veterinarians recognize that a righting reflex does not make falls safe for cats. In practical terms, itching in cats can be caused by fleas, allergies, parasites, or infection. For domestic-cat care and behavior, |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 2 | 5108f90c066e53004e8f61ab58078ac391c1f6c415c3f95d17ed2b277df7d2f8 | 1409–2205 | 0.634568095 | for a large portion of the day. Cats can jump several times their own body height. Cats use the flexible spine and powerful hind limbs to accelerate and jump. Cats generally walk on their toes, a posture known as digitigrade locomotion. The cat family is called Felidae. Lions are the only wild cats that routinely live in large social groups called prides. Tigers are the largest living cat species by average body mass. The rusty-spotted cat is among the smallest wild cat species. The black-footed cat is a small wild cat native to southern Africa. Snow leopards are adapted to cold mountainous environments in Central and South Asia. Snow leopards have long thick tails that help with balance and insulation. Clouded leopards have proportionally large canine teeth. Jaguars are native to the |
| 2 | 77 | 72aa1eb2e6deaff078b8bc3ddc9d664e3207b27d621bb99dc931e91dab946918 | 53985–54784 | 0.629444957 | in a multi-cat home, it is relevant that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that a cat's preferred resting place can change with temperature and household activity. In practical terms, indoor-only cats often avoid several hazards associated with unrestricted outdoor roaming. Researchers and veterinarians recognize that play fighting between kittens helps develop social and motor skills. When observing Nala under low-light conditions, it is relevant that breed tendencies do not predict every individual cat's behavior. Researchers and veterinarians recognize that a righting reflex does not make falls safe for cats. In practical terms, itching in cats can be caused by fleas, allergies, parasites, or infection. For domestic-cat care and behavior, |
| 3 | 141 | 49948b6d00e8fbbf669b9443778bb7784fea795ae7fb80d9578857de2665ad5a | 98855–99655 | 0.628297627 | observing Simba when resting on an elevated perch, it is relevant that resource distribution is important in multi-cat households. In practical terms, a typical feline pregnancy is about 63 to 65 days. A useful feline fact is that play behavior in kittens helps develop coordination and hunting skills. One characteristic of cats is that cats groom themselves by licking their fur with a rough tongue. An important detail about feline biology is that cats can suffer serious injuries from falls despite their agility. One characteristic of cats is that cats can suffer serious injuries from falls despite their agility. Researchers and veterinarians recognize that cats have excellent sensitivity to small movements. One characteristic of cats is that the tapetum lucidum helps cats see in low-light |

#### How long are cats pregnant?

Ranking classification: `{"custom_sequential_vs_custom_batch": "different", "ollama_vs_custom_batch": "different", "ollama_vs_custom_sequential": "identical"}`

**ollama**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 28 | b102a9f015a67ee3d192c40baf4eaafd1f7865e9a893a242231a4d80371eb388 | 19626–20425 | 0.827663243 | from milk to solid food. Kittens require frequent feeding because of their small stomachs and high energy needs. Play fighting between kittens helps develop social and motor skills. Bite inhibition can be influenced by interactions with littermates. Cats reach sexual maturity within their first year, although timing varies. Female cats can have multiple litters in a year under favorable conditions. Gestation in domestic cats lasts roughly two months. A typical feline pregnancy is about 63 to 65 days. Litter size varies with age, breed, health, and genetics. Spaying prevents pregnancy and eliminates heat cycles. Neutering male cats prevents reproduction and often reduces roaming and urine marking. Cats can live well into their teens with appropriate care. Some domestic cats live beyond 20 |
| 2 | 66 | 09edfacefcf37da46fad307df80b990c2eb325924ea7d55f6475ec72c94f0d7e | 46308–47100 | 0.763151407 | varies with genetics, environment, preventive care, nutrition, and disease. When observing Felix when exploring a new room, it is relevant that shelves and window perches can increase usable vertical territory for indoor cats. An important detail about feline biology is that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that a cat's individual personality is shaped by genetics, early experience, environment, and learning. Researchers and veterinarians recognize that hairballs form when swallowed hair accumulates in the gastrointestinal tract and is vomited. Researchers and veterinarians recognize that target training can be used to teach cats to follow a visual target. An important detail about feline biology is that abrupt diet changes can cause |
| 3 | 104 | 4ad84ffad38dea1da3ec1306d1211fc937a49d19ccea48ffb3449e7c469c8c04 | 72927–73726 | 0.746471763 | on vision, hearing, and smell while hunting. Researchers and veterinarians recognize that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that cats scratch surfaces to maintain claws, stretch muscles, and leave visual and scent marks. A useful feline fact is that dilated pupils can occur because of low light, excitement, fear, or medical causes. For domestic-cat care and behavior, remember that changes in vocalization patterns can justify veterinary evaluation. An important detail about feline biology is that unequal pupil size is called anisocoria and can warrant veterinary evaluation. When observing Misty during early kitten development, it is relevant that cats evolved from desert-adapted ancestors and often have a relatively low thirst drive. A useful |

**custom_sequential**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 28 | b102a9f015a67ee3d192c40baf4eaafd1f7865e9a893a242231a4d80371eb388 | 19626–20425 | 0.827663243 | from milk to solid food. Kittens require frequent feeding because of their small stomachs and high energy needs. Play fighting between kittens helps develop social and motor skills. Bite inhibition can be influenced by interactions with littermates. Cats reach sexual maturity within their first year, although timing varies. Female cats can have multiple litters in a year under favorable conditions. Gestation in domestic cats lasts roughly two months. A typical feline pregnancy is about 63 to 65 days. Litter size varies with age, breed, health, and genetics. Spaying prevents pregnancy and eliminates heat cycles. Neutering male cats prevents reproduction and often reduces roaming and urine marking. Cats can live well into their teens with appropriate care. Some domestic cats live beyond 20 |
| 2 | 66 | 09edfacefcf37da46fad307df80b990c2eb325924ea7d55f6475ec72c94f0d7e | 46308–47100 | 0.763151586 | varies with genetics, environment, preventive care, nutrition, and disease. When observing Felix when exploring a new room, it is relevant that shelves and window perches can increase usable vertical territory for indoor cats. An important detail about feline biology is that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that a cat's individual personality is shaped by genetics, early experience, environment, and learning. Researchers and veterinarians recognize that hairballs form when swallowed hair accumulates in the gastrointestinal tract and is vomited. Researchers and veterinarians recognize that target training can be used to teach cats to follow a visual target. An important detail about feline biology is that abrupt diet changes can cause |
| 3 | 104 | 4ad84ffad38dea1da3ec1306d1211fc937a49d19ccea48ffb3449e7c469c8c04 | 72927–73726 | 0.746472001 | on vision, hearing, and smell while hunting. Researchers and veterinarians recognize that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that cats scratch surfaces to maintain claws, stretch muscles, and leave visual and scent marks. A useful feline fact is that dilated pupils can occur because of low light, excitement, fear, or medical causes. For domestic-cat care and behavior, remember that changes in vocalization patterns can justify veterinary evaluation. An important detail about feline biology is that unequal pupil size is called anisocoria and can warrant veterinary evaluation. When observing Misty during early kitten development, it is relevant that cats evolved from desert-adapted ancestors and often have a relatively low thirst drive. A useful |

**custom_batch**

| Rank | Index | Chunk ID | Offsets | Score | Retrieved text |
| ---: | ---: | --- | --- | ---: | --- |
| 1 | 28 | b102a9f015a67ee3d192c40baf4eaafd1f7865e9a893a242231a4d80371eb388 | 19626–20425 | 0.827834666 | from milk to solid food. Kittens require frequent feeding because of their small stomachs and high energy needs. Play fighting between kittens helps develop social and motor skills. Bite inhibition can be influenced by interactions with littermates. Cats reach sexual maturity within their first year, although timing varies. Female cats can have multiple litters in a year under favorable conditions. Gestation in domestic cats lasts roughly two months. A typical feline pregnancy is about 63 to 65 days. Litter size varies with age, breed, health, and genetics. Spaying prevents pregnancy and eliminates heat cycles. Neutering male cats prevents reproduction and often reduces roaming and urine marking. Cats can live well into their teens with appropriate care. Some domestic cats live beyond 20 |
| 2 | 66 | 09edfacefcf37da46fad307df80b990c2eb325924ea7d55f6475ec72c94f0d7e | 46308–47100 | 0.760746539 | varies with genetics, environment, preventive care, nutrition, and disease. When observing Felix when exploring a new room, it is relevant that shelves and window perches can increase usable vertical territory for indoor cats. An important detail about feline biology is that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that a cat's individual personality is shaped by genetics, early experience, environment, and learning. Researchers and veterinarians recognize that hairballs form when swallowed hair accumulates in the gastrointestinal tract and is vomited. Researchers and veterinarians recognize that target training can be used to teach cats to follow a visual target. An important detail about feline biology is that abrupt diet changes can cause |
| 3 | 77 | 72aa1eb2e6deaff078b8bc3ddc9d664e3207b27d621bb99dc931e91dab946918 | 53985–54784 | 0.745558441 | in a multi-cat home, it is relevant that a typical feline pregnancy is about 63 to 65 days. One characteristic of cats is that a cat's preferred resting place can change with temperature and household activity. In practical terms, indoor-only cats often avoid several hazards associated with unrestricted outdoor roaming. Researchers and veterinarians recognize that play fighting between kittens helps develop social and motor skills. When observing Nala under low-light conditions, it is relevant that breed tendencies do not predict every individual cat's behavior. Researchers and veterinarians recognize that a righting reflex does not make falls safe for cats. In practical terms, itching in cats can be caused by fleas, allergies, parasites, or infection. For domestic-cat care and behavior, |

## 14. Bottleneck Analysis

### MEASURED FACTS

- Current C++ batch preparation spent 36.053 s embedding versus 1.912 ms building the VectorStore and 1.718 ms ingesting/chunking.
- Current online custom retrieval spent 14.563 ms on mean query embedding, while search-only was 0.150 ms.
- The largest measured current preparation component is custom_sequential embedding at 42.309 s; within the production custom path, embedding is also dominant.

### HYPOTHESES / INTERPRETATIONS

- Hypothesis: the sequential→batch difference comes primarily from multi-sequence inference and may also include fewer binding crossings and changed allocation/conversion behavior; this benchmark does not isolate those causes.
- The requested estimate about whether true llama.cpp batching is worth pursuing is superseded: it is already implemented. The measured batch result is direct evidence for or against this implementation, not a projection.

## 15. Comparison With Previous Benchmark

The checked-in previous report measured 150-line Ollama embedding at 5.373 s, custom sequential at approximately 3.018 s, Ollama query embedding at 24.108 ms, and custom query embedding at approximately 6.985 ms.

Fresh Suite 1 measured 5.305 s, 2.663 s, 31.600 ms, and 14.563 ms, respectively. Hardware is the same, but runtime state and the current native build may differ.

Current-vs-historical embedding-time ratios were 6.30x for Ollama, 15.89x for C++ sequential, and 18.29x for C++ batch. These are workload-expansion ratios, not regressions: Suite 2 has 317 much longer overlapping chunks versus 150 short lines.

The task description also cited older approximate 11.097 s Ollama / 7.052 s custom database times. No matching checked-in raw result was found, so those approximations are preserved only as context and are not used in calculations.

The old Python cosine-search result is not comparable to current retrieval: all fresh searches use C++ `VectorStore`, while the prior Python path scanned Python vectors, recomputed norms, and sorted all results.

## 16. Limitations

- The historical source file has grown to 2,000 lines; Suite 1 assumes the first 150 lines are the original set. Its read timing necessarily reads the current file before slicing.
- CPU placement was requested with Ollama `num_gpu=0`; live `ollama ps` output is recorded, but server internals and thread defaults are not made identical to the custom build.
- The Ollama manifest's content-addressed digest matched the local GGUF hash, but the service-owned blob could not be independently opened and rehashed from this session.
- Ollama cold first-request proxy is asymmetric with the C++ constructor measurement.
- Filesystem/model page caches, CPU frequency, thermals, and background activity were not controlled.
- Retrieval checks five fixed queries; this is consistency evidence, not a complete relevance evaluation.
- The current pipeline produces a final 1-character chunk; the benchmark intentionally measures actual production output rather than filtering it.
- Backend embedding scores may differ despite identical model bytes because the runtimes and request/pooling details can differ.
- Quantized multi-sequence inference produced small but real vector drift versus one-sequence inference; cosine/component statistics and retrieval rankings are reported rather than assuming byte identity.

- Backend database trials ran in fixed Ollama→sequential→batch order, so frequency/thermal drift is not fully counterbalanced. The trial ranges are retained in JSON.
- End-to-end custom retrieval uses the same single-query `embed()` path for sequential and batch stores; differences larger than the sub-millisecond search gap are run-to-run timing noise, not an online batching effect.

## 17. Recommended Next Optimization

Persist and reload the completed embeddings/VectorStore for unchanged documents. True multi-sequence batching is already present; persistence is the highest-leverage next step because it removes repeat startup embedding rather than trying to make the dominant work incrementally faster. Any persistence implementation must retain corpus/model/config hashes and verify retrieval equivalence.

## Measured Facts vs Hypotheses

All numerical tables above are measured facts from this run. Explanations explicitly labeled hypothesis/speculation are not established causes.
