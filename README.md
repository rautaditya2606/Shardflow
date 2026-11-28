# ShardFlow

<p align="center">
  <a href="https://github.com/rautaditya2606/Shardflow"><img src="https://img.shields.io/badge/ShardFlow-Distributed%20LLM%20Inference-7c3aed?style=for-the-badge&logo=pytorch&logoColor=white" alt="ShardFlow Banner"></a>
  <br/>
  <a href="https://github.com/rautaditya2606/Shardflow/actions"><img src="https://img.shields.io/badge/Tests-47%20Passed-10b981?style=flat-square" alt="Tests"></a>
  <a href="https://github.com/rautaditya2606/Shardflow/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"></a>
  <a href="https://pytorch.org"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch" alt="PyTorch"></a>
  <a href="https://huggingface.co"><img src="https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=flat-square&logo=huggingface" alt="HuggingFace"></a>
  <a href="https://gradio.app"><img src="https://img.shields.io/badge/Gradio-Web%20Chat%20UI-orange?style=flat-square" alt="Gradio"></a>
</p>

<p align="center">
  <strong>Run 7B, 14B, and 32B LLMs across pooled free GPUs (Kaggle/Colab) over the internet with speculative acceleration.</strong>
</p>

---

## Why ShardFlow?

Standard distributed inference breaks down over the public internet because wide-area network (WAN) latency (~80–150ms round-trip) creates massive communication bubbles. 

**ShardFlow solves this** by combining:
- **Neural Speculative Decoding ($K=4..8$)**: Proposes multiple tokens in advance on secondary GPUs, multiplying tokens delivered per network round-trip.
- **Pipelined Speculation (`--async-spec`)**: While one round is on the wire, Node 0 already drafts and sends the next one; Node 1 discards it if the guess was wrong.
- **CUDA Graphs with Length-Bucketed KV Cache**: Captured decode/verify graphs on both nodes and the drafter, attending only to the cache slots a conversation actually uses.
- **Zero-Copy TCP Relay**: Bridges NAT firewalls and notebooks with framed raw binary float16 tensor transport (<1.5ms overhead).
- **Instant Web Chat UI**: Built-in Gradio chat interface with public link sharing, multi-turn memory, and live TPS/TTFT telemetry.
- **4-bit NF4 Quantization & Zero-RAM Loading**: Run 32B models on free 16GB T4/P100 GPUs without CPU RAM bottlenecks.

```
+------------------------------------------------------------------------------------------------+
|  Benchmark: Qwen2.5-7B (FP16) split across 2 Kaggle sessions (T4) via an EC2 TCP relay (Ohio)   |
|  3 prompts x 128 tokens, greedy, Qwen2.5-0.5B drafter, K=4                                      |
|                                                                                                |
|  Eager speculative decoding:            12.14 TPS avg   (TTFT 617 ms)                          |
|  + CUDA graphs, async spec, KV buckets: 26.13 TPS avg   (max 29.63, TTFT 167 ms)  ===> 2.15x   |
+------------------------------------------------------------------------------------------------+
```

---

## Quickstart: Run in 2 Minutes on Free Kaggle / Colab

You need two free notebook instances (e.g. **Kaggle Instance A** and **Kaggle Instance B**).

### Step 1: Start Node 1 (Instance B -- Terminal Slice & Verifier)
Run this cell first. It loads layers 14..28 + LM Head and waits for Node 0:

```python
# CELL 1: Start Node 1 (Instance B)
import os
os.environ["HF_HOME"] = "/kaggle/working/hf_home"
os.environ["SHARDFLOW_RELAY_HOST"] = "3.23.174.207" # Public EC2 Relay
os.environ["SHARDFLOW_RELAY_PORT"] = "9500"

%cd /kaggle/working
!git clone https://github.com/rautaditya2606/Shardflow.git 2>/dev/null || true
%cd /kaggle/working/Shardflow
!git pull
!pip install -q transformers==4.57.1 accelerate safetensors

!python scripts/kaggle_node1.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --layer-start 14 \
    --layer-end 28 \
    --device cuda:0 \
    --static-kv \
    --cuda-graphs \
    --max-spec-k 8
```

Node 1 reconnects to the relay on its own after every Node 0 run, so you can leave it running.

---

### Step 2: Start Node 0 (Instance A -- Initiator + Drafter + Web UI)
Run this cell second. It loads layers 0..14 + `Qwen2.5-0.5B` drafter on `cuda:1`, pairs with Node 1, and launches the interactive Chat UI:

```python
# CELL 2: Start Node 0 (Instance A)
import os
os.environ["HF_HOME"] = "/kaggle/working/hf_home"
os.environ["SHARDFLOW_RELAY_HOST"] = "3.23.174.207" # Public EC2 Relay
os.environ["SHARDFLOW_RELAY_PORT"] = "9500"

%cd /kaggle/working
!git clone https://github.com/rautaditya2606/Shardflow.git 2>/dev/null || true
%cd /kaggle/working/Shardflow
!git pull
!pip install -q transformers==4.57.1 accelerate safetensors gradio

!python scripts/kaggle_node0.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --draft-model Qwen/Qwen2.5-0.5B-Instruct \
    --draft-device cuda:1 \
    --spec-k 4 \
    --cuda-graphs \
    --async-spec \
    --layer-start 0 \
    --layer-end 14 \
    --web-ui \
    --share
```

Both notebooks need the **GPU T4 x2** accelerator and internet enabled. Replace `--web-ui` with `--benchmark` to run the 3-prompt throughput test, or `--cli` for a terminal chat.

**That's it!** Open the generated `https://<id>.gradio.live` link or use the inline notebook widget to chat in real-time.

---

## Interactive Web Chat UI & Live Telemetry

When Node 0 launches, it serves an interactive streaming chat interface with live telemetry badges on every response:

```
Tokens: 128 | TTFT: 133.0 ms | Decode Time: 4.29 s | Speed: 29.63 TPS | Draft Accept Rate: 64.6% (93/144) | Pipelined Rounds Hit: 12/34
```
*(Real output from the benchmark run in the table below.)*

### UI Features:
- **Real-Time Token Streaming**: Watch tokens appear as they are verified on Node 1.
- **Multi-Turn Memory**: Automatic chat template formatting preserves full conversation history.
- **Interactive Controls**: Sliders for Temperature, Top-P, Max Tokens, System Prompt, and Speculative Lookahead Depth ($K$). Sampling settings are sent with every frame, so Node 1 samples with exactly what the UI selected.
- **Alternative CLI Mode**: Prefer terminal? Add `--cli` to chat in a continuous terminal loop.
- **Benchmark Mode**: Add `--benchmark` to run the automated 3-prompt throughput evaluation.

---

## Model Scaling Recipes

| Model | Size | Precision | Node 0 Layers | Node 1 Layers | Drafter | Memory / Node |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Qwen 2.5 7B** | 7B (28L) | FP16 | `0..14` | `14..28` | `Qwen2.5-0.5B` (cuda:1) | ~7.6 GB |
| **Qwen 2.5 14B** | 14.7B (48L) | 4-bit NF4 | `0..24` | `24..48` | `Qwen2.5-0.5B` (cuda:1) | ~5.8 GB |
| **Qwen 2.5 32B** | 32.5B (64L) | 4-bit NF4 | `0..32` | `32..64` | `Qwen2.5-0.5B` (cuda:1) | ~11.4 GB |
| **Llama 3.1 8B** | 8B (32L) | FP16 | `0..16` | `16..32` | Prompt N-gram / 1B | ~8.4 GB |

> **To run in 4-bit mode**: Simply add `--4bit` to both the Node 0 and Node 1 launch commands.

---

## Performance Benchmarks

### Qwen2.5-7B on 2 Kaggle T4 sessions (November 2026)

Both Kaggle sessions ran in Council Bluffs, Iowa; traffic goes through the EC2 relay in Ohio (~43 ms network round trip).
Node 0 holds layers 0..14 on `cuda:0` and the `Qwen2.5-0.5B` drafter on `cuda:1`; Node 1 holds layers 14..28 + LM head.
`--benchmark` mode: 3 fixed prompts x 128 tokens, greedy decoding.

| Configuration | Avg TPS | Max TPS | Avg TTFT |
|---|:---:|:---:|:---:|
| Speculative K=4, eager | 12.14 | 13.83 | 617 ms |
| + CUDA graphs on Node 0 | 15.96 | 17.71 | 164 ms |
| + `--async-spec` (pipelined rounds) | 19.90 | 23.02 | 168 ms |
| + CUDA graphs on Node 1 | 20.45 | 23.30 | 170 ms |
| + length-bucketed KV cache (current) | **26.13** | **29.63** | 167 ms |
| Same, `--spec-k 8 --adaptive-k` | 23.88 | 28.76 | 146 ms |

Every K=4 row above produced identical output (same tokens, same 123 rounds, 3.11 tokens per round); each optimization changes speed only.

Per prompt, current configuration (K=4):

| Prompt | Draft Accept | Tokens / Round | Speed |
|---|:---:|:---:|:---:|
| Explain quantum entanglement in simple terms. | 60.8% | 3.43 | 29.52 TPS |
| Write a Python function to compute Fibonacci numbers using dynamic programming. | 64.6% | 3.58 | 29.63 TPS |
| What are the key advantages of pipeline parallelism for distributed LLM inference? | 38.5% | 2.54 | 19.22 TPS |

**Speed depends mostly on how predictable the text is for the drafter.** Short, well-known answers go much faster: with `--spec-k 8 --max-tokens 64` (measured before the KV-bucket change) the quantum prompt reached **31.12 TPS** (86% of drafts accepted) while the hardest prompt ran at 11.18 TPS. For general use, `--spec-k 4` gave the best average.

<details>
<summary><strong>Click to view earlier measurements (August 2026, Iowa <-> Oregon, 86ms RTT)</strong></summary>

| Test Prompt Topic | Speculative Drafter | Accept Rate | Generated | Speed | vs Baseline |
|---|---|:---:|:---:|:---:|:---:|
| **Explain Quantum Entanglement** | `Qwen2.5-0.5B` ($K=8$) | **65.0%** | 63 tokens | **28.10 TPS** | **5.71x** |
| **Fibonacci Dynamic Programming** | `Qwen2.5-0.5B` ($K=8$) | **39.2%** | 63 tokens | **19.13 TPS** | **3.89x** |
| **Pipeline Parallelism Advantages** | `Qwen2.5-0.5B` ($K=8$) | **24.4%** | 60 tokens | **13.69 TPS** | **2.78x** |
| *Non-Speculative Baseline (K=0)* | *None* | *N/A* | *63 tokens* | *4.92 TPS* | *1.00x* |

These were measured over ~63 tokens per prompt, where the opening of an answer is easiest to predict; the 28.10 TPS figure is the single best prompt, and the 3-prompt average was 20.31 TPS.
</details>

<details>
<summary><strong>Click to view 14.7B Parameter Scaling Benchmark (Qwen2.5-14B)</strong></summary>

```
===================================================================================================================
 IN-FLIGHT SPECULATIVE WINDOW RESULTS (Qwen2.5-14B Target + Qwen2.5-0.5B Drafter, K=8)
===================================================================================================================
Window |    TPS | TTFT (ms) | Tok/Round | Full Hit % | Bubble (ms) | N0 Fwd (ms) | N1 Comp (ms) | Net RTT (ms)
-------------------------------------------------------------------------------------------------------------------
     1 |  14.43 |     423.8 |      4.31 |      26.2% |       84.34 |       84.34 |        84.15 |       235.25
===================================================================================================================
```

Even with a **29.4x parameter discrepancy** between drafter (0.5B) and target (14.7B), ShardFlow achieved **65.0% peak acceptance** and **20.17 TPS**.
</details>

<details>
<summary><strong>Click to view ShardFlow Architecture Evolution (v1 to v2.1, August 2026 measurements)</strong></summary>

| Version | Transport / Pipeline Architecture | Draft Engine | Speculative K | Tok/Round | Quantum TPS | Speedup |
|---|---|---|:---:|:---:|:---:|:---:|
| **v1.0** | REST Relay (Gateway in loop) | None | K=0 | 1.00 | **2.27 TPS** | 0.46x |
| **v2.0 (Base)** | Direct Peer-to-Peer TCP Relay | None | K=0 | 1.00 | **4.92 TPS** | 1.00x |
| **v2.0 (N-gram)** | Direct Peer-to-Peer TCP Relay | N-gram Matcher | K=4 | 1.66 | **7.72 TPS** | 1.57x |
| **v2.0 (Eager)** | Direct Peer-to-Peer TCP Relay | `Qwen2.5-0.5B` (Eager) | K=8 | 4.36 | **11.91 TPS** | 2.42x |
| **v2.1 (Async Spec)** | Direct Peer-to-Peer TCP Relay | `Qwen2.5-0.5B` (StaticCache) | **K=8** | **4.07** | **20.31 TPS** (Peak: **28.10**) | **4.13x** (Peak: **5.71x**) |

</details>

---

## Architecture & How It Works

```mermaid
graph LR
    classDef client fill:#1e1e2e,stroke:#cba6f7,stroke-width:2px,color:#cdd6f4
    classDef node0 fill:#11111b,stroke:#a6e3a1,stroke-width:2px,color:#cdd6f4
    classDef node1 fill:#11111b,stroke:#fab387,stroke-width:2px,color:#cdd6f4
    classDef relay fill:#181825,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4

    Client["User / Web UI"]:::client
    
    subgraph Node0["Node 0 (Kaggle A)"]
        N0_GPU0["GPU 0: Layers 0..14"]:::node0
        N0_GPU1["GPU 1: 0.5B Drafter"]:::node0
    end

    Relay["AWS EC2 TCP Relay"]:::relay

    subgraph Node1["Node 1 (Kaggle B)"]
        N1_GPU0["GPU 0: Layers 14..28 + Verifier"]:::node1
    end

    Client -->|"Prompt"| N0_GPU0
    N0_GPU1 -.->|"Propose K Drafts"| N0_GPU0
    N0_GPU0 -->|"Binary Tensor"| Relay
    Relay -->|"Forward"| N1_GPU0
    N1_GPU0 -->|"Verify & Sample"| Relay
    Relay -->|"Accepted Tokens"| N0_GPU0
    N0_GPU0 -->|"Stream Tokens"| Client
```

1. **Dual-GPU Drafting**: On Node 0, GPU 1 runs the draft model (`Qwen2.5-0.5B`) to propose $K$ candidate tokens; GPU 0 then runs its layers over the current token plus all $K$ candidates in one pass.
2. **Zero-Copy TCP Forwarding**: Hidden states are framed (`>Q` big-endian length prefix, plus drafts, round IDs and sampling settings) and piped over plain outbound TCP to the relay, which works inside notebook sandboxes that block tunnels.
3. **Speculative Verification**: Node 1 runs the rest of the model over all candidates in a single forward pass, accepts the matching prefix plus one bonus token, and rolls the KV cache back to the accepted length on both nodes.
4. **Pipelined Rounds** (`--async-spec`): Node 0 assumes the in-flight round will be fully accepted, guesses its bonus token, and sends the next round immediately. Node 1 runs it only if that guess was right; otherwise it replies "stale" and Node 0 rolls back.
5. **CUDA Graphs** (`--cuda-graphs`, `--static-kv`): Decode and verify steps on both nodes and the drafter replay captured graphs. One graph is captured per verify length (up to `--max-spec-k` + 1) and per KV-cache bucket (256/512/1024/2048 slots), so short conversations don't pay for attending to the full cache.
6. **Correct Stop Tokens**: Generation stops on the tokenizer's own end-of-text / end-of-turn tokens (for Qwen: `<|endoftext|>`, `<|im_end|>`).

### Key Flags

| Flag | Node | What it does |
|---|:---:|---|
| `--spec-k N` | 0 | Draft tokens per round (4 is the best measured average on T4) |
| `--async-spec` | 0 | Pipelined speculation: send the next round while the current one is in flight |
| `--adaptive-k` | 0 | Vary K per round between 2 and `--spec-k` based on recent acceptance |
| `--cuda-graphs` | 0, 1 | Capture CUDA graphs (Node 0 enables its static KV cache automatically) |
| `--static-kv` | 1 | Static KV cache on Node 1 (required for its CUDA graphs) |
| `--max-spec-k N` | 1 | Largest K Node 0 may send; verify graphs are captured for lengths 2..N+1 |
| `--benchmark` / `--web-ui` / `--cli` | 0 | Run mode |

---

## OpenAI-Compatible API Usage

ShardFlow includes an OpenAI-compatible FastAPI Gateway (`/v1/chat/completions`):

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="shardflow-key",
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Explain quantum entanglement in simple terms."}],
    max_tokens=128,
    stream=True,
)

for chunk in response:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

---

## Local Development & Testing

```bash
# Clone and install with dev dependencies
git clone https://github.com/rautaditya2606/Shardflow.git
cd Shardflow
pip install -e ".[dev,quantization,ui]"

# Run full test suite (47 passed)
python -m pytest -p no:opik tests/
```

---

## License

Distributed under the [MIT License](LICENSE).
