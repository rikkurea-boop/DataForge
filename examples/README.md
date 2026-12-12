# DataForge Quick-Start Examples

Try DataForge in under a minute using the bundled sample datasets in this directory.

| File | Purpose | Where to Use |
| :--- | :--- | :--- |
| [`sample_notes.txt`](sample_notes.txt) | Clean technical notes for ingestion, QA checks, and export | CLI (`dataforge run --profile text`) or Desktop **Workspace / Ingest** |
| [`sample_sft.jsonl`](sample_sft.jsonl) | 6 chat-formatted SFT rows (`messages` schema) | Desktop **Studio → Import SFT File** |
| [`sample_steering_pairs.jsonl`](sample_steering_pairs.jsonl) | 4 contrastive pairs (`concise` trait) | CLI `dataforge studio pairs-add` or Desktop **Steering** tab |

---

## 1. Dataset Preparation (1-Minute CLI Run)

```bash
dataforge init --workspace ./demo-workspace
dataforge run --workspace ./demo-workspace --source ./examples/sample_notes.txt --profile text
dataforge status --workspace ./demo-workspace
```

After inspecting the active run ID from `dataforge status`, export the curated dataset:

```bash
dataforge export --workspace ./demo-workspace --run RUN_ID --output ./demo-export
```

---

## 2. Import SFT Pairs in `DataForge.app`

1. Open **DataForge** and select or create a workspace folder.
2. Go to the **Studio / Fine-Tune** dataset picker and choose **Import SFT File** → select `examples/sample_sft.jsonl`.
3. Choose either **Local Compute** (`mps` / `cuda` / `cpu` via your PyTorch Python path) or **Google Colab** (OAuth / `.ipynb` export).

---

## 3. Try Contrastive Steering Pairs

Add a sample behavioral pair via CLI (or enter the prompt/positive/negative responses directly in the **Steering** tab):

```bash
dataforge studio pairs-add \
  --workspace ./demo-workspace \
  --trait concise \
  --prompt "Explain what a KV cache is." \
  --positive "KV cache stores past attention keys and values so autoregressive generation only computes projections for the new token." \
  --negative "To understand what a KV cache is, let us first take a step back and trace the entire history of sequence modeling..."
```

See [`AGENTS.md`](../AGENTS.md) if you want an AI coding or desktop agent to walk through these steps automatically.

## Preference Examples (DPO/ORPO)

Файл `sample_preference.jsonl` содержит примеры пар предпочтений (prompt / chosen / rejected) для обучения в формате DPO/ORPO.

### Как использовать

1. Импортируй `sample_preference.jsonl` как preference-датасет (dataforge init -> preference import).
2. Убедись, что формат соответствует JSONL: одна пара предпочтений на строку.
### Формат строки

Каждая строка — это JSON-объект с полями:

- `prompt`: исходный запрос пользователя.

- `chosen`: предпочтительный (хороший) ответ.
- `rejected`: менее предпочтительный (плохой) ответ.
