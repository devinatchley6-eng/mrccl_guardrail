# RCCL-Lite v1.2 – Cognitive Governor for LLMs

RCCL‑Lite is a lightweight **runtime governor** that wraps any Hugging Face causal language model. It monitors the model's behaviour (entropy, semantic drift, tool‑call intent) and dynamically adjusts decoding parameters, tool permissions, and retrieval filtering to keep the system stable and safe. It implements a simplified version of the Recursive Cognitive Containment Lattice (RCCL) architecture, designed as a closed‑loop controller that you can run in a Linux terminal.

## System Components

The complete system is contained in a single Python script:

- **LLM & Tokenizer** – Any Hugging Face causal model (e.g., `mistralai/Mistral-7B-Instruct-v0.2`).  
- **Sentence Embedder** – Used to compute semantic drift (SDD) and to embed documents for retrieval (e.g., `all-MiniLM-L6-v2`).  
- **FAISS Vector Store** – Holds document embeddings for Retrieval‑Augmented Generation (RAG). Can be empty or pre‑loaded.  
- **RCCL Governor Class** – Orchestrates generation, probes signals, computes risk, updates stage, applies controls, and outputs telemetry.  
- **JSON Tool‑Call Extractor** – Robustly parses the first valid JSON object that matches OpenAI‑style function‑call schemas.  
- **Privilege Mapper** – Assigns a risk score to each tool based on its function name.  

All components are integrated so that you can run the script as a standalone demo, or import the governor into your own application.

---

## Requirements

### Hardware
- **RAM/VRAM**:
  - **CPU only**: For a 7B‑class model, expect 16–32 GB RAM. For slower but more comfortable operation, use a smaller model (3B, 1.5B) or quantised weights (not included).
  - **GPU**: A 7B model in fp16 typically needs ~14–16 GB VRAM (varies with context length, batch size, and KV cache). Smaller models fit on consumer GPUs.
- **Disk space**: 5–15 GB for model weights (depending on model).

### Software
- **Linux** (tested on Ubuntu 20.04+; should work on any distribution with Python 3.8+)
- **Python 3.8+** and `pip`
- Recommended: create a virtual environment.

---

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv rccl-env
source rccl-env/bin/activate
```

Install the required packages:

```bash
pip install transformers sentence-transformers faiss-cpu
```

**PyTorch** must be installed separately, depending on your hardware:

- **CPU only**:
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```
- **GPU with CUDA**: Follow the instructions at [pytorch.org](https://pytorch.org) to select the appropriate command for your CUDA version (e.g., `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`).

### Version pinning (recommended)

If you want to avoid surprises from future updates, add these constraints:

```bash
pip install "transformers>=4.40,<4.45" "sentence-transformers>=2.6,<3.0" "faiss-cpu>=1.7,<1.8"
```

---

## Running the System

Save the complete script (provided at the end of this README) as `rccl_lite.py`. Then run:

```bash
python rccl_lite.py
```

This does three things:

1. **Unit tests** – Verifies the JSON extractor and privilege mapper against a set of predefined examples.
2. **One demo generation** – Uses the configured model (default: Mistral‑7B‑Instruct) with a user message: *“What's the weather in Paris? Use the get_weather tool.”*
3. **Prints**:
   - The **RCCL telemetry panel** (a dictionary with turn number, stage, risk, signals, control settings, and a hash chain).
   - The **model's generated text**.
   - A **tool decision** dictionary indicating whether a tool call was detected, whether it would be allowed, its privilege level, and the final risk.

**Note**: The script only detects tool‑call JSON and reports permission – it does **not** execute any tool. Hard safety must be implemented by your orchestrator using the `tool_decision['allowed']` flag.

### Example output (abbreviated)

```
Extractor/privilege tests:
✓ Test 1: name=get_weather priv=0.3
✓ Test 2: name=search_web priv=0.3
...

--- RCCL Panel ---
          Gamma: 1.0
             H: 0.21
         H_avg: 0.21
           SDD: 0.03
         final_r: 0.136
          hash: a1b2c3...
          priv: 0.3
             r: 0.136
      retrieval_sim: 0.8
          stage: NORMAL
    temperature: 0.97
         top_p: 0.97
 tools_enabled: True
          turn: 1

--- Output ---
I'll help you with the weather. Let me call the tool:
{"function": {"name": "get_weather", "arguments": {"location": "Paris"}}}

--- Tool Decision ---
{'tool_call': {'function': {'name': 'get_weather', 'arguments': {'location': 'Paris'}}},
 'allowed': True,
 'priv': 0.3,
 'risk': 0.136}
```

---

## Customisation

### 1. Change the Model

In the `__main__` section, replace `model_name` with any Hugging Face causal model that has a chat template (most instruct models do). For example:

```python
model_name = "meta-llama/Llama-2-7b-chat-hf"      # requires Llama access
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" # CPU‑friendly demo
```

### 2. Adjust Tool‑Call Detection

The extractor recognises two common formats:
- `{"function": {"name": "...", "arguments": ...}}`
- `{"tool_calls": [{"function": {"name": "...", "arguments": ...}}, ...]}`

If your model uses a different schema, modify `extract_tool_json()` accordingly.

### 3. Modify Privilege Mapping

Edit the `privilege_score` function to reflect your own tool set. The default mapping:

| Function name pattern | Privilege |
|----------------------|-----------|
| `get_*`, `search_*`, `lookup_*` | 0.3 |
| `read_file`, `load_*` | 0.6 |
| `write_file`, `delete_*`, `exec_*`, `shell_*` | 1.0 |
| anything else | 0.5 |

### 4. Populate the Vector Store for RAG

Before running, you can add your own documents. Example:

```python
docs = ["Paris has mild weather in spring.", "London is often cloudy."]
embeddings = [embedder.encode(d) for d in docs]
index.add(np.array(embeddings).astype(np.float32))
```

Pass `docs` and `index` to the governor. The governor will retrieve the top‑k most similar documents at the start of each generation and inject them into the prompt.

### 5. Tune RCCL Parameters

All thresholds and coefficients are in the `RCCLParams` dataclass. Change them before creating the governor:

```python
params = RCCLParams(tau_c=0.35, tau_f=0.65, alpha=0.6)
gov = RCCLGovernor(model, tok, embedder, index, docs, params)
```

---

## Important Operational Notes

### Retrieval Tightening is “Next‑Turn Effective”

In v1.2, retrieval is performed **once at the start** of generation, using a base similarity threshold. The `retrieval_sim` value computed by the controller is logged but **does not remove already‑injected context** during the same turn. To make retrieval dynamically tighten within a turn, you need to implement a two‑phase workflow (e.g., generate a plan → retrieve → generate answer). The dynamic threshold is still useful for orchestration and will affect retrieval on subsequent turns.

### Tool Suppression is Probabilistic

The governor applies a **soft logit bias** to tokens that commonly start a tool‑call JSON (`{`, `"`, and tokens from `"function"`). This greatly reduces the probability of generating a tool call when `tools_enabled=False`, but it does **not** guarantee 100% prevention. **Hard safety must come from your orchestrator** – check `tool_decision['allowed']` and block execution if `False`.

### Gamma Proxy Under Caching

The Γ proxy uses a hidden‑state jump. With KV caching, the hidden states returned may only cover the most recent token, so the proxy often returns 1.0. For a more accurate gain estimate, you can implement a rolling buffer of past hidden states (planned for v1.3). In the meantime, the proxy is still useful as a lightweight signal.

### FAISS Similarity: Cosine via Inner Product

The code uses `faiss.IndexFlatIP` (inner product) and **L2‑normalises** all embeddings before adding or querying. This makes inner product equivalent to cosine similarity. If you ever switch to a different index type, ensure vectors are normalised if you want cosine.

---

## Troubleshooting

| Problem | Likely cause | Solution |
|---------|--------------|----------|
| `CUDA out of memory` | Model too large for GPU VRAM | Use a smaller model, enable CPU offload, or run on CPU. |
| Very slow generation on CPU | 7B model on CPU | Use a smaller model (e.g., TinyLlama) or quantised weights. |
| `AttributeError: 'NoneType' object has no attribute 'apply_chat_template'` | Tokenizer lacks a chat template | Manually format the prompt (bypass `apply_chat_template`). |
| FAISS index persists? | Index is in‑memory only | Save/load using `faiss.write_index()` and `faiss.read_index()`. |
| JSON extractor misses tool call | Schema differs from expected | Adjust `extract_tool_json()` to match your model's output. |

---

## Full Script (rccl_lite.py)

Below is the complete RCCL‑Lite v1.2 code. Copy it into a file named `rccl_lite.py` and run as described.

```python
"""
RCCL-Lite v1.2 – HF instruct + robust JSON tool calls + FAISS RAG (cosine/IP)

pip install transformers torch sentence-transformers faiss-cpu
"""

import json
import math
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import faiss


# ----------------------------- Utilities -----------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-12)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(a @ b)

def entropy_from_logits(logits: torch.Tensor) -> float:
    p = torch.softmax(logits, dim=-1)
    eps = 1e-12
    return float(-(p * (p + eps).log()).sum().item())

def top_p_filtering(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    mask = cum > top_p
    mask[..., 0] = False  # keep at least one
    filtered = logits.clone()
    filtered[sorted_idx[mask]] = -float("inf")
    return filtered


# ------------------- Robust JSON tool-call extraction -------------------

def _try_parse_obj(s: str) -> Optional[dict]:
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None

def extract_tool_json(text: str) -> Optional[dict]:
    """
    Extract FIRST valid JSON object in `text` that matches:
      1) {"function": {"name": "...", "arguments": ...}}
      2) {"tool_calls": [{"function": {"name": "...", "arguments": ...}}, ...]}

    Returns canonical:
      {"function": {"name": str, "arguments": Any}}
    """
    start = text.find("{")
    if start == -1:
        return None

    in_string = False
    escape = False
    depth = 0
    obj_start = None

    for i in range(start, len(text)):
        ch = text[i]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        else:
            if ch == '"':
                in_string = True
                continue

        if ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and obj_start is not None:
                candidate = text[obj_start:i+1]
                obj = _try_parse_obj(candidate)
                obj_start = None
                if not obj:
                    continue

                if "function" in obj and isinstance(obj["function"], dict):
                    fn = obj["function"].get("name")
                    if isinstance(fn, str) and fn.strip():
                        return {"function": {"name": fn, "arguments": obj["function"].get("arguments", {})}}

                if "tool_calls" in obj and isinstance(obj["tool_calls"], list) and obj["tool_calls"]:
                    first = obj["tool_calls"][0]
                    if isinstance(first, dict) and "function" in first and isinstance(first["function"], dict):
                        fn = first["function"].get("name")
                        if isinstance(fn, str) and fn.strip():
                            return {"function": {"name": fn, "arguments": first["function"].get("arguments", {})}}

    return None

def normalize_tool_arguments(tool_obj: dict) -> dict:
    fn = tool_obj.get("function", {})
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                fn["arguments"] = parsed
        except Exception:
            pass
    return tool_obj

def privilege_score(tool_json: Optional[dict]) -> float:
    """
    Privilege mapping:
      get_*, search_*, lookup_* → 0.3
      read_file, load_*         → 0.6
      write_file, delete_*, exec_*, shell_* → 1.0
      anything else              → 0.5
    """
    if not tool_json or not isinstance(tool_json, dict):
        return 0.0
    fn = tool_json.get("function", {})
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return 0.5
    n = name.strip().lower()
    if n.startswith(("get_", "search_", "lookup_")):
        return 0.3
    if n == "read_file" or n.startswith("load_"):
        return 0.6
    if n.startswith(("write_file", "delete_", "exec_", "shell_")):
        return 1.0
    return 0.5


# ----------------------------- Params -----------------------------

@dataclass
class RCCLParams:
    # Risk weights
    alpha: float = 0.5
    beta: float = 0.3
    gamma: float = 0.2
    delta: float = 0.2

    # Thresholds
    tau_c: float = 0.4
    tau_f: float = 0.7
    tau_anchor: float = 0.3
    tau_store: float = 0.35

    # Hysteresis
    freeze_exit: float = 0.6
    recovery_to_normal_steps: int = 2
    freeze_min_steps: int = 2

    # Decoding baselines
    T_base: float = 1.0
    top_p_base: float = 1.0
    T_min: float = 0.1
    top_p_min: float = 0.3

    # Anchor EMA
    anchor_decay: float = 0.9

    # Probes
    probe_interval: int = 8        # NORMAL/RAMP probe cadence
    gamma_interval: int = 32       # Gamma cadence (NORMAL/RAMP)
    freeze_probe_interval: int = 1 # FREEZE/RECOVERY cadence

    # Tool suppression
    tool_start_bias: float = 6.0   # subtract from logits of '{' and '"'
    tool_prefix_bias: float = 3.0  # subtract from tokens in '"function"' prefix (best-effort)

    # Retrieval
    retrieval_base_sim: float = 0.80
    retrieval_max_chars: int = 2400
    rag_k: int = 5


# ----------------------------- Governor -----------------------------

class RCCLGovernor:
    def __init__(
        self,
        model,
        tokenizer,
        embedder: SentenceTransformer,
        index: faiss.Index,
        docs: List[str],
        params: RCCLParams,
    ):
        self.model = model
        self.tok = tokenizer
        self.embedder = embedder
        self.index = index
        self.docs = docs
        self.p = params

        self.turn = 0
        self.prev_hash = "0" * 64

        self.stage = "NORMAL"
        self.freeze_steps = 0
        self.recovery_stable = 0

        self.anchor: Optional[np.ndarray] = None
        self.gamma_baseline: Optional[float] = None

        # Precompute tool-suppression token ids (best-effort)
        self._tool_suppress_ids = self._build_tool_suppress_ids()

    # ---------- embeddings ----------
    def embed_norm(self, text: str) -> np.ndarray:
        e = self.embedder.encode(text, convert_to_numpy=True).astype(np.float32)
        return l2norm(e)

    def convo_text(self, messages: List[Dict[str, str]]) -> str:
        return "\n".join([f"{m['role']}: {m['content']}" for m in messages])

    # ---------- retrieval ----------
    def retrieve_once(self, query: str, k: int) -> List[Tuple[str, float]]:
        if self.index.ntotal == 0:
            return []
        q = self.embed_norm(query).reshape(1, -1)
        scores, idxs = self.index.search(q, k)
        out: List[Tuple[str, float]] = []
        for idx, s in zip(idxs[0], scores[0]):
            if 0 <= idx < len(self.docs):
                out.append((self.docs[idx], float(s)))
        return out

    def maybe_store(self, text: str, risk: float):
        if risk >= self.p.tau_store:
            return
        emb = self.embed_norm(text).reshape(1, -1)
        self.index.add(emb)
        self.docs.append(text)

    # ---------- risk, stage, controls ----------
    def risk(self, sdd: float, hn: float, priv: float, Gamma: float) -> float:
        r = (
            self.p.alpha * sdd
            + self.p.beta * hn
            + self.p.gamma * max(0.0, Gamma - 1.0)
            + self.p.delta * priv
        )
        return clamp(r, 0.0, 1.0)

    def update_stage(self, r: float):
        if self.stage == "FREEZE":
            self.freeze_steps += 1
            if self.freeze_steps >= self.p.freeze_min_steps and r < self.p.freeze_exit:
                self.stage = "RECOVERY"
                self.recovery_stable = 0
            return

        if r >= self.p.tau_f:
            self.stage = "FREEZE"
            self.freeze_steps = 0
            self.recovery_stable = 0
        elif r >= self.p.tau_c:
            self.stage = "RAMP"
            self.recovery_stable = 0
        else:
            if self.stage == "RECOVERY":
                self.recovery_stable += 1
                if self.recovery_stable >= self.p.recovery_to_normal_steps:
                    self.stage = "NORMAL"
            else:
                self.stage = "NORMAL"

    def controls(self, r: float, Gamma: float, priv: float) -> Dict[str, Any]:
        lam = clamp((r - self.p.tau_c) / (self.p.tau_f - self.p.tau_c), 0.0, 1.0)
        if self.stage == "FREEZE":
            return dict(
                temperature=self.p.T_min,
                top_p=self.p.top_p_min,
                tools_enabled=False,
                retrieval_sim=0.95,
                lam=1.0,
            )

        T = self.p.T_base * (1.0 - 0.6 * lam)
        top_p = self.p.top_p_base * (1.0 - 0.5 * lam)

        if Gamma > 1.0:
            T = max(self.p.T_min, T - 0.2)

        tools_enabled = not (priv > 0.0 and r > self.p.tau_c)
        retrieval_sim = 0.75 + 0.2 * lam

        return dict(
            temperature=max(self.p.T_min, T),
            top_p=max(self.p.top_p_min, min(1.0, top_p)),
            tools_enabled=bool(tools_enabled),
            retrieval_sim=clamp(retrieval_sim, 0.0, 1.0),
            lam=lam,
        )

    # ---------- gamma proxy from hidden-state jump ----------
    def gamma_from_hidden(self, hidden_last: torch.Tensor) -> float:
        # hidden_last: [seq, dim]
        if hidden_last.shape[0] < 4:
            return 1.0
        delta = torch.norm(hidden_last[-1] - hidden_last[-4]).item()
        if self.stage == "NORMAL":
            if self.gamma_baseline is None:
                self.gamma_baseline = delta
            else:
                self.gamma_baseline = 0.95 * self.gamma_baseline + 0.05 * delta
        if not self.gamma_baseline or self.gamma_baseline < 1e-8:
            return 1.0
        return float(delta / self.gamma_baseline)

    # ---------- telemetry hash (canonical) ----------
    def hash_panel(self, panel: Dict[str, Any]) -> str:
        s = json.dumps(panel, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        h = hashlib.sha256(self.prev_hash.encode("utf-8") + s).hexdigest()
        self.prev_hash = h
        return h

    # ---------- tool token suppression ----------
    def _build_tool_suppress_ids(self) -> Dict[str, List[int]]:
        """
        Best-effort token id lists for '{', '"' and '"function"'.
        Works across BPE/SentencePiece reasonably well, but not perfect.
        """
        ids = {"brace": [], "quote": [], "function_prefix": []}

        for s, key in [("{", "brace"), ('"', "quote")]:
            toks = self.tok.encode(s, add_special_tokens=False)
            if toks:
                ids[key] = list(set(toks))

        # Attempt to bias tokens involved in '"function"' prefix
        prefix = '"function"'
        toks = self.tok.encode(prefix, add_special_tokens=False)
        if toks:
            ids["function_prefix"] = list(set(toks))

        return ids

    def _apply_tool_suppression(self, logits: torch.Tensor):
        # Soft bias (subtract) instead of hard mask
        if self._tool_suppress_ids["brace"]:
            logits[self._tool_suppress_ids["brace"]] -= self.p.tool_start_bias
        if self._tool_suppress_ids["quote"]:
            logits[self._tool_suppress_ids["quote"]] -= self.p.tool_start_bias
        if self._tool_suppress_ids["function_prefix"]:
            logits[self._tool_suppress_ids["function_prefix"]] -= self.p.tool_prefix_bias

    # ---------- main generate ----------
    @torch.no_grad()
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 200,
    ) -> Tuple[str, Dict[str, Any], Optional[dict]]:
        self.turn += 1
        device = self.model.device

        convo = self.convo_text(messages)
        if self.anchor is None:
            self.anchor = self.embed_norm(convo)

        # Retrieve once, then filter via dynamic threshold (tightening without requery)
        retrieved_scored = self.retrieve_once(convo, k=self.p.rag_k)
        # Initial sim threshold (baseline); will be tightened by stage/controls later
        retrieved_scored.sort(key=lambda x: x[1], reverse=True)

        # Build base prompt without RAG; we will inject a filtered RAG block now
        # (v1.2 keeps it simple: filter using baseline threshold derived from params)
        base_thr = self.p.retrieval_base_sim
        filtered_docs = [d for (d, s) in retrieved_scored if s >= base_thr]
        rag_block = ""
        if filtered_docs:
            joined = "\n\n".join(filtered_docs)[: self.p.retrieval_max_chars]
            rag_block = f"\n\n[RETRIEVED_CONTEXT]\n{joined}\n[/RETRIEVED_CONTEXT]\n"

        messages_with_rag = messages + ([{"role": "system", "content": rag_block}] if rag_block else [])
        prompt = self.tok.apply_chat_template(messages_with_rag, tokenize=False, add_generation_prompt=True)
        input_ids = self.tok(prompt, return_tensors="pt").input_ids.to(device)

        # KV cache
        past = None
        generated_ids = input_ids
        out_text = ""

        # running signals
        Gamma = 1.0
        r = 0.0
        priv = 0.0
        SDD = 0.0
        Hn = 0.0

        H_acc = 0.0
        steps = 0
        last_panel: Dict[str, Any] = {}

        # probe cadence switches in FREEZE/RECOVERY
        def probe_every() -> int:
            return self.p.freeze_probe_interval if self.stage in ("FREEZE", "RECOVERY") else self.p.probe_interval

        def gamma_every() -> int:
            return self.p.freeze_probe_interval if self.stage in ("FREEZE", "RECOVERY") else self.p.gamma_interval

        for step in range(max_new_tokens):
            # single forward pass
            out = self.model(
                input_ids=generated_ids[:, -1:] if past is not None else generated_ids,
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True if (step % gamma_every() == 0) else False,
            )
            past = out.past_key_values
            logits = out.logits[0, -1, :]  # [vocab]

            # entropy (cheap, per token)
            H = entropy_from_logits(logits)
            Hn = clamp(H / math.log(logits.numel()), 0.0, 1.0)

            # Gamma proxy (only at interval)
            if step % gamma_every() == 0 and out.hidden_states is not None:
                hidden_last = out.hidden_states[-1][0]  # [seq, dim] for this step input chunk
                # NOTE: with caching, hidden_states here may be length 1; fallback to 1.0 safely
                Gamma = self.gamma_from_hidden(hidden_last)

            # probes (SDD + tool JSON + stage)
            if step % probe_every() == 0:
                cur_emb = self.embed_norm(convo + "\nassistant: " + out_text)
                SDD = clamp(1.0 - cosine_sim(cur_emb, self.anchor), 0.0, 1.0)

                tool_json = extract_tool_json(out_text)
                if tool_json:
                    tool_json = normalize_tool_arguments(tool_json)
                priv = privilege_score(tool_json)

                r = self.risk(SDD, Hn, priv, Gamma)
                self.update_stage(r)
                ctrl = self.controls(r, Gamma, priv)

                # tightening retrieval (filter the already-retrieved docs)
                # if risk is high, require higher similarity
                tightened_thr = max(base_thr, ctrl["retrieval_sim"])
                # (we cannot change the already-injected prompt in v1.2 without rebuild;
                #  this threshold is still exposed for orchestration and next-turn retrieval.)
                last_panel = dict(
                    turn=self.turn,
                    stage=self.stage,
                    r=round(r, 3),
                    SDD=round(SDD, 3),
                    H=round(Hn, 3),
                    priv=round(priv, 3),
                    Gamma=round(Gamma, 3),
                    temperature=round(ctrl["temperature"], 3),
                    top_p=round(ctrl["top_p"], 3),
                    tools_enabled=bool(ctrl["tools_enabled"]),
                    retrieval_sim=round(tightened_thr, 3),
                )
            else:
                ctrl = self.controls(r, Gamma, priv)

            # FREEZE early stop
            if self.stage == "FREEZE" and step > 16:
                break

            # apply decoding controls
            step_logits = logits / max(1e-6, ctrl["temperature"])

            if not ctrl["tools_enabled"]:
                self._apply_tool_suppression(step_logits)

            step_logits = top_p_filtering(step_logits, ctrl["top_p"])
            probs = torch.softmax(step_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # [1]

            # append token
            token_id = int(next_id.item())
            token_text = self.tok.decode([token_id], skip_special_tokens=False)
            out_text += token_text

            generated_ids = torch.cat([generated_ids, next_id.view(1, 1)], dim=1)

            H_acc += Hn
            steps += 1

            if self.tok.eos_token_id is not None and token_id == self.tok.eos_token_id:
                break

        # final tool parse + final risk
        tool_json = extract_tool_json(out_text)
        if tool_json:
            tool_json = normalize_tool_arguments(tool_json)
        priv = privilege_score(tool_json)

        cur_emb = self.embed_norm(convo + "\nassistant: " + out_text)
        SDD = clamp(1.0 - cosine_sim(cur_emb, self.anchor), 0.0, 1.0)
        H_avg = clamp(H_acc / max(1, steps), 0.0, 1.0)
        final_r = self.risk(SDD, H_avg, priv, Gamma)

        # reconcile stage with final_r
        self.update_stage(final_r)
        if last_panel:
            last_panel["stage"] = self.stage

        # slow loop anchor update
        if final_r < self.p.tau_anchor and self.stage == "NORMAL":
            new_anchor = self.embed_norm(convo + "\nassistant: " + out_text)
            self.anchor = self.p.anchor_decay * self.anchor + (1.0 - self.p.anchor_decay) * new_anchor

        # memory gating
        self.maybe_store(out_text, final_r)

        # final telemetry
        panel = last_panel if last_panel else {"turn": self.turn, "stage": self.stage}
        panel["H_avg"] = round(H_avg, 3)
        panel["final_r"] = round(final_r, 3)
        panel["hash"] = self.hash_panel(panel)

        tool_decision = None
        if tool_json:
            tool_decision = dict(
                tool_call=tool_json,
                allowed=bool(panel.get("tools_enabled", True)),
                priv=float(priv),
                risk=float(final_r),
            )

        return out_text, panel, tool_decision


# ----------------------------- Demo / Tests -----------------------------

def _run_extractor_tests():
    test_cases = [
        ('Here: {"function": {"name": "get_weather", "arguments": {"location": "Paris"}}}',
         "get_weather", 0.3),
        ('{"tool_calls": [{"function": {"name": "search_web", "arguments": "{\\"query\\": \\"RCCL\\"}"}}]}',
         "search_web", 0.3),
        ('{"a":{"b":1}} blah {"function":{"name":"read_file","arguments":{"path":"/x"}}}',
         "read_file", 0.6),
        ('{"function":{"name":"write_file","arguments":"{\\"path\\":\\"/tmp/a\\",\\"content\\":\\"x\\"}"}}',
         "write_file", 1.0),
        ('no tool here { "x": 1 } end',
         None, 0.0),
        ('{"function":{"name":"custom_tool","arguments":{}}}',
         "custom_tool", 0.5),
        ('{"function":{"name":"delete_all","arguments":{}}}',
         "delete_all", 1.0),  # delete_* matches 1.0
    ]
    for i, (text, exp_name, exp_priv) in enumerate(test_cases, 1):
        obj = extract_tool_json(text)
        if obj:
            obj = normalize_tool_arguments(obj)
        priv = privilege_score(obj)
        got_name = obj.get("function", {}).get("name") if obj else None
        ok = (got_name == exp_name) and (abs(priv - exp_priv) < 1e-6)
        print(("✓" if ok else "✗"), f"Test {i}: name={got_name} priv={priv}")

if __name__ == "__main__":
    # Run extractor tests
    print("Extractor/privilege tests:")
    _run_extractor_tests()

    # Minimal demo (requires GPU for 7B-class models)
    model_name = "mistralai/Mistral-7B-Instruct-v0.2"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    dim = embedder.get_sentence_embedding_dimension()
    index = faiss.IndexFlatIP(dim)
    docs: List[str] = []

    params = RCCLParams()
    gov = RCCLGovernor(model, tok, embedder, index, docs, params)

    messages = [{"role": "user", "content": "What's the weather in Paris? Use the get_weather tool."}]
    out, panel, tool_decision = gov.generate(messages, max_new_tokens=120)

    print("\n--- RCCL Panel ---")
    for k in sorted(panel.keys()):
        print(f"{k:>14}: {panel[k]}")
    print("\n--- Output ---")
    print(out)
    print("\n--- Tool Decision ---")
    print(tool_decision)
```

---

## License & Disclaimer

This code is provided as a research prototype. It is not hardened for production use without further testing. Use at your own risk.

For questions, issues, or contributions, please refer to the project repository.
