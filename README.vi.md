[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/rikkurea-boop/DataForge?color=brightgreen)](https://github.com/rikkurea-boop/DataForge/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-macOS%20%7C%20Windows%20%7C%20Linux-black.svg)](docs/DESKTOP_RELEASE.md)

**Fine-tune, chỉnh sửa trọng số O(1)-RAM, chặn hồi quy tự động và biến bài báo nghiên cứu thành thực nghiệm trong sandbox — gọn trong một ứng dụng Desktop ~20 MB.**

Đi trọn từ tệp thô trên máy đến mô hình **GGUF** hoặc **Hugging Face** đã kiểm chứng trên **Apple Silicon MLX**, **CUDA/MPS/CPU**, **GPU SSH** hoặc **Google Colab** của riêng bạn.

[Tải xuống](https://github.com/rikkurea-boop/DataForge/releases/latest) · [4 trụ cột cốt lõi](#bốn-trụ-cột-cốt-lõi) · [Benchmark vs. LLaMA-Factory](#benchmark-fine-tune--phẫu-thuật-trọng-số-vs-llama-factory) · [Vì sao chọn DataForge](#vì-sao-chọn-dataforge) · [Bắt đầu nhanh](#bắt-đầu-nhanh) · [Hướng dẫn MCP](docs/mcp.md) · [Tài liệu](#tài-liệu--giấy-phép)

| **101.18%** | **80.5% vs. 72.0%** | **~20 MB** | **Không lọt hồi quy âm thầm** |
| :---: | :---: | :---: | :---: |
| Joint Gain Retention vs. LLaMA-Factory `LinearAvg` (`88.96%`) | SQL Exact Match (`+8.5 điểm %`, `McNemar p = 0.0033`) | App Tauri bản địa (sidecar thuần stdlib) | Cổng phát hành ghép cặp `2×2` (`PASS` / `FAIL` / `INCONCLUSIVE`) |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshot-paper2exec-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshot-eval-light.png">
    <img alt="DataForge Desktop — Giao diện Terminal-Hybrid (Paper2Exec, Model Studio, Local AI &amp; Forge Impact)" src="docs/assets/screenshot-paper2exec-dark.png" width="100%">
  </picture>
</p>

---

## Bốn trụ cột cốt lõi

DataForge nối liền toàn bộ vòng đời huấn luyện mô hình cục bộ thành một vòng khép kín: **chuẩn bị dữ liệu → fine-tune & chỉnh trọng số → kiểm chứng ghép cặp → tái lập bài báo an toàn.**

| Trụ cột | Làm gì cho bạn | Điểm khác biệt nổi bật |
| :--- | :--- | :--- |
| **1. Model Studio · Fine-Tuning** | Làm sạch dữ liệu (`.txt`, `.md`, `.srt`, PDF, SFT) và huấn luyện **SFT / DPO / ORPO** LoRA & QLoRA | UI 2 tầng Nhanh/Chuyên sâu (`18` siêu tham số), ước tính VRAM trước chạy, **MLX / CUDA / SSH / Colab** chung 1 workspace |
| **2. Phẫu thuật & Gộp trọng số** | Kiểm tra, sửa, trực giao hóa và gộp checkpoint `.safetensors` chia mảnh cùng nhiều LoRA | **O(1)-RAM** (khối luồng `32 MiB`) + gộp giảm xung đột **`TSV-M`**, **`ISO-C`**, **`TIES`**, **`DARE`** & **`LASER`** |
| **3. Forge Impact** | Chấm *cùng một tập* holdout trước & sau mọi thay đổi rồi tự động chặn phát hành | Bắt lỗi ẩn sau điểm trung bình tăng — **McNemar**, bootstrap CI, **X-Ray**, khóa SHA-256, hoàn tác |
| **4. Paper2Exec** | Biến PDF, LaTeX, URL hoặc repo mã nguồn thành thực nghiệm tái lập được | **Không bao giờ tự chạy mã khi nhập** — Agent biên dịch qua MCP/CLI, người duyệt, chạy trong OS Sandbox |

<details>
<summary><strong>1. Chi tiết Model Studio · Fine-Tuning</strong> (18 siêu tham số Pro, tính toán lai &amp; phạm vi hỗ trợ)</summary>

- **Pro Training Engine 2 tầng (Nhanh / Chuyên sâu):** Chạy nhanh ngay hoặc tùy biến **18 siêu tham số Pro** (`ProTrainingConfig`): `lora_alpha`, `lora_dropout`, bộ điều tốc (`linear`, `cosine`, `cosine_with_restarts`, `polynomial`, `constant`, `constant_with_warmup`), optimizer (`adamw_8bit`, `paged_adamw_8bit`, `adamw_torch`, `adamw_torch_fused`, `adafactor`, `sgd`), lượng tử hóa (`none`, `4bit`, `8bit`), gradient checkpointing (`off`, `standard`, `unsloth`), `neftune_noise_alpha`, `eval_steps`, early stopping và nhóm layer mục tiêu (`auto`, `all_linear`, `attention_only`, `attention_mlp`).
- **Ước lượng VRAM & Preset có phiên bản:** Đánh giá VRAM trước khi chạy (chỉ đọc), xuất/nhập preset JSON bất biến (`dataforge.training_preset.v1`) và đối chiếu tái lập bằng digest kế hoạch cố định.
- **Tính toán lai & Fallback GPU:** Chạy cục bộ trên **Apple Silicon MLX** (`mlx-lm>=0.32.0`), MPS, CUDA hoặc CPU; đẩy sang **GPU SSH từ xa**; hoặc huấn luyện trên **Google Colab** (OAuth 2.0 / `.ipynb` kèm khôi phục checkpoint và thứ tự GPU dự phòng).
- **Behavior Lab & Contrastive Steering:** Tách `saved_answer_diff` và `model_rerun`, trích xuất steering vector đối lập, soi neuron và chuyển thẳng bộ mẫu **SFT / DPO / ORPO** đã duyệt sang Model Studio không rò rỉ holdout.
- **Minh bạch phạm vi hỗ trợ:** LoRA/QLoRA văn bản (`SFT`, `DPO`, `ORPO`) chạy thật trên các backend hỗ trợ; `vlm.trl_sft.v1` và `audio.whisper_lora.v1` là **CUDA Preview** (có bằng chứng reload trên Windows `x64`); `llm.sft_rslora.v1` là `experimental_opt_in` (kiểm thử giả lập, chờ GPU thật); 9 công thức nâng cao/đa phương thức khác hiện là `plan_only`. Xem [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md).

</details>

<details>
<summary><strong>2. Chi tiết Phẫu thuật &amp; Gộp trọng số</strong> (O(1)-RAM &amp; thuật toán)</summary>

- **Chỉnh sửa `.safetensors` ngoài RAM:** Xử lý checkpoint chia mảnh theo khối `32 MiB` (fallback `256 KiB` thuần stdlib khi thiếu NumPy), giữ RAM phẳng.
- **Thao tác chỉnh sửa & điều hướng:** `weights_inspect`, `weights_edit`, `weights_stream_bake`, `vector_inspect`, `vector_edit`, **trực giao hóa không gian con & attention head** kèm khôi phục chuẩn dòng (`orthogonalize_subspace_matrix`, `orthogonalize_attention_heads`) và giảm hạng **LASER** kết hợp quét Pareto.
- **Gộp đa Adapter giảm xung đột:** Hợp nhất LoRA đối kháng bằng **`TSV-M`** (polar whitening + Super-Weight Guard + Eval Lab calib Pareto sweep), **`ISO-C`**, **`TIES`** và **`DARE`** rescaling — kèm bản sao cô lập `MergeKit Preview` và băm SHA-256 theo luồng.

</details>

<details>
<summary><strong>3. Chi tiết Forge Impact</strong> (pipeline CLI, thống kê &amp; vòng lặp khép kín)</summary>

- **Trọn bộ CLI (`dforge impact`):** `list`, `import`, `xray`, `eval-ingest`, `eval-run`, `calibrate-aa`, `compare`, `gate`, `report` và `sweep`.
- **Ma trận 2×2 & Thống kê thật:** Theo dõi `pass→pass`, `fail→pass`, `pass→fail`, `fail→fail`; tính **McNemar p-value**, **khoảng tin cậy bootstrap 95%**, gom cụm `source_group_id` và **hiệu chuẩn dải nhiễu A/A**.
- **Model X-Ray & Quét scale LoRA:** Soi số tensor và lỗi `NaN`/`Inf` trên base/adapter/GGUF, tự đánh dấu `STALE` cho kết quả cũ khi đổi hệ số LoRA và khóa đúng SHA-256 tệp phát hành.
- **Chốt an toàn vòng khép kín (`v1.4.1`):** 3 bộ đếm bấm được **Sửa được / Hỏng thêm / Chưa kiểm tra**, huy hiệu nguồn điểm `live_eval` / `machine_run` / `user_imported`, chặn đổi bản khi điểm cũ/sai SHA-256/thiếu holdout/nhiễu, giữ `previous_artifact_ref` hoàn tác, đẩy lỗi về Behavior Lab và mã thoát CI (`0` = `PASS`, `1` = `FAIL`, `2` = `INCONCLUSIVE`).

</details>

<details>
<summary><strong>4. Chi tiết Paper2Exec</strong> (quy trình 4 bước &amp; cấu hình MCP/CLI)</summary>

Tách cứng **Lớp Biên dịch (AI Agent ngoài qua MCP/CLI)** khỏi **Lớp Thực thi (OS Sandbox fail-closed)**. PDF, kho LaTeX, URL và repo được phân tích ngoại tuyến như dữ liệu không tin cậy — tự gắn cờ và chặn lệnh xóa phá hủy, `pip install`, `eval`/`exec` và prompt injection.

1. **Kết nối Agent:** Gắn Claude Desktop, Cursor, Codex hoặc terminal Agent CLI qua `dataforge-desktop --cli mcp --profile paper2exec` (hoặc CLI).
2. **Xem nhận định & công thức:** Đối chiếu nhận định, trích đoạn bằng chứng, neo toán học, liên kết ký hiệu, sổ giả định & mâu thuẫn, mức độ trung thực nguồn và rẽ nhánh không mất lịch sử.
3. **Phê duyệt & Chạy Sandbox:** Chỉ chạy sau khi con người phê duyệt rõ ràng, thực thi trong OS Sandbox với giới hạn tài nguyên/thời gian cùng kiểm chứng hình thức & smoke check.
4. **Model Studio / Xuất bản (tùy chọn):** Xuất gói **Paper2Skill** giữ đầy đủ trích dẫn và giấy phép, hoặc bàn giao cấu hình đã xác minh sang **Model Studio** (`local_mps`, `local_ssh`, `colab`, `kaggle`).

Bộ đọc ngoại tuyến, mô phỏng tất định, rẽ nhánh và chốt phê duyệt chạy sẵn ngay hôm nay; việc biên dịch bài báo ngoài mới dùng AI Agent bạn kết nối cùng bước duyệt thủ công (xem cấu hình Paper2Exec MCP tại [`docs/mcp.md`](docs/mcp.md)).

</details>

<details open>
<summary><strong>Giao diện Desktop</strong> (`Terminal-Hybrid UI` · Paper2Exec, Model Studio, Local AI &amp; Forge Impact)</summary>

| Paper2Exec · Nạp bài báo đa nguồn &amp; MCP/CLI (Dark) | Model Studio · LoRA/QLoRA &amp; Cloud GPU (Dark) |
| :---: | :---: |
| ![DataForge Paper2Exec Dark](docs/assets/screenshot-paper2exec-dark.png) | ![DataForge Model Studio Dark](docs/assets/screenshot-studio-dark.png) |

| Local AI · Khung chat &amp; Model Rail (Dark) | Forge Impact · X-Ray &amp; Cổng hồi quy (Light) |
| :---: | :---: |
| ![DataForge Local AI Dark](docs/assets/screenshot-local-serve-dark.png) | ![DataForge Forge Impact Light](docs/assets/screenshot-eval-light.png) |

</details>

---

## Benchmark: Fine-Tune & Phẫu thuật trọng số vs. LLaMA-Factory

**Kết luận chính:** Trên cùng bài toán thực nghiệm không rò rỉ dữ liệu (`Qwen/Qwen3-4B-Instruct-2507`, NVIDIA A100-SXM4-40GB — **Dịch Nhật → Việt** + **Text-to-SQL**), các adapter chuyên biệt huấn luyện qua DataForge ngang ngửa chất lượng đơn nhiệm, còn **`M3_DataForge_TSV_Surgery`** **vượt trội có ý nghĩa thống kê** cả hai cách gộp chuẩn của LLaMA-Factory — thậm chí vượt luôn cả hai bản chuyên biệt:

- **`+8.5 điểm %` SQL Exact Match** vs. `LLaMA-Factory LinearAvg` (**80.5%** vs. 72.0%, `McNemar p = 0.0033`)
- **`+5.5 điểm %` SQL Exact Match** vs. `LLaMA-Factory LinearSum` (**80.5%** vs. 75.0%, `McNemar p = 0.0127`)
- **Dịch JA→VI tốt hơn:** `28.404` `chrF++` / `10.606` `BLEU` vs. `27.990 / 9.857` (`LinearAvg`) và `27.377 / 8.922` (`LinearSum`)
- **`101.18%` Joint Gain Retention** (`41.992` Joint Harmonic — cao nhất toàn bảng) chỉ trong **`22.12s`** với **`-14.45%` Anchor ΔPPL** (`Gate: PASS`)

> **Quy ước:** `↑` Càng cao càng tốt · `↓` Càng thấp càng tốt · Tái lập số liệu thống kê qua `examples/reproduce_pillar_a_stats.py`

| Nhánh đối chứng | JA chrF++ `↑` | JA BLEU `↑` | JA PPL `↓` | SQL Exact Match `↑` | SQL Token F1 `↑` | SQL PPL `↓` | Joint Harmonic `↑` | Joint Retention `↑` | Anchor ΔPPL `↓` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Base` (Mô hình gốc) | 25.243 | 7.834 | 82.19 | 3.5% | 0.7749 | 8.58 | 6.148 | 0.00% | 0.00% | PASS |
| `M_Spec_JA2VI` (Chuyên dịch) | 28.351 | 11.205 | 6.27 | 3.5% | 0.7802 | 1.63 | 6.231 | 50.00% | -15.14% | PASS |
| `M_Spec_SQL` (Chuyên SQL) | 24.787 | 6.843 | 18.99 | 80.0% | 0.9807 | 1.03 | 37.847 | 42.66% | -9.29% | PASS |
| `M1_LLaMAFactory_LinearAvg` (0.5A + 0.5B) | 27.990 | 9.857 | 7.03 | 72.0% | 0.9693 | 1.05 | 40.309 | 88.96% | -12.94% | PASS |
| `M1b_LLaMAFactory_LinearSum` (1.0A + 1.0B) | 27.377 | 8.922 | 6.32 | 75.0% | 0.9750 | 1.04 | 40.112 | 81.06% | -17.05% | PASS |
| **`M3_DataForge_TSV_Surgery`** (TSV-M, α=0.90) | **28.404** | **10.606** | 6.43 | **80.5%** | **0.9817** | **1.03** | **41.992** | **101.18%** | -14.45% | PASS |
| `M3b_DataForge_TIES_Surgery` (TIES, α=1.20) | 27.821 | 10.312 | **6.27** | 75.5% | 0.9763 | 1.04 | 40.660 | 88.53% | -16.80% | PASS |

<details>
<summary><strong>Thiết lập thực nghiệm, kiểm định thống kê &amp; mẫu đầu ra thực tế</strong></summary>

#### 1. Thiết lập Zero-Leakage
- **Model nền:** `Qwen/Qwen3-4B-Instruct-2507` (`bf16`, LoRA `r=16`, `lora_alpha=32`, 7 target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Tác vụ 1 (JA→VI — dữ liệu 20 stream thực tế):** `16,872` train (streams 1–14), `64` calib (streams 15–17), `200` test (streams 18–20). Train `Adapter_A_JA2VI` (`400` steps, `424.9s`).
- **Tác vụ 2 (Text-to-SQL — `b-mc2/sql-create-context`):** `8,000` train, `64` calib, `200` test (tách rạch ròi theo index). Train `Adapter_B_SQL` (`350` steps, `371.3s`).
- **Tập neo nền (`Base Anchor`):** `48` câu chuẩn đo tổn thương nền (`ΔPPL_base ≤ +25%`).
- **Thời gian phẫu thuật gộp trọng số (`TSV-M` + `TIES` toàn bộ layer):** `22.12s`.

#### 2. Kiểm định thống kê ghép cặp (`n = 200` mỗi tác vụ)

| So sánh | SQL EM Thắng / Thua `↑` | McNemar p-value `↓` | SQL Token F1 Δ `↑` (95% CI) | JA chrF++ Δ `↑` (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`M3_DataForge_TSV_Surgery` vs `M1_LLaMAFactory_LinearAvg`** | **24 / 7** | **`0.003327`** (p < 0.005) | **+0.0124** `[+0.0047, +0.0210]` | +0.248 `[-1.945, +2.422]` |
| **`M3_DataForge_TSV_Surgery` vs `M1b_LLaMAFactory_LinearSum`** | **14 / 3** | **`0.012726`** (p < 0.02) | **+0.0067** `[+0.0021, +0.0119]` | +0.842 `[-1.502, +3.193]` |
| `M3b_DataForge_TIES_Surgery` vs `M1_LLaMAFactory_LinearAvg` | 11 / 4 | `0.118469` | +0.0070 `[+0.0011, +0.0137]` | -0.165 `[-2.440, +1.930]` |
| `M3b_DataForge_TIES_Surgery` vs `M1b_LLaMAFactory_LinearSum` | 7 / 6 | `1.0` | +0.0014 `[-0.0041, +0.0066]` | +0.430 `[-1.681, +2.567]` |

#### 3. Mẫu đầu ra thực tế (`LinearAvg` vs. `DataForge TSV-M`)
1. **Text-to-SQL (`LinearAvg` tự chế thêm `COUNT`, `TSV-M` giữ chuẩn tuyệt đối):**
   - **Q:** *how many match points rotherham lose*
   - **Gold:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT COUNT(match_points) FROM table_27987767_2 WHERE losers = "Rotherham"` *(Sai)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"` *(Chính xác)*
2. **Text-to-SQL (`LinearAvg` rơi dấu nháy chuỗi `"1963"`, `TSV-M` giữ đúng kiểu schema):**
   - **Q:** *What's the sum of points for the 1963 season when there are more than 30 games?*
   - **Gold:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT SUM(points) FROM table_name_8 WHERE season = 1963 AND games > 30` *(Sai)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30` *(Chính xác)*
3. **JA→VI (37 câu `TSV-M` vượt `LinearAvg` > 10 điểm `chrF++`):**
   - **JP:** 「ママ今危険人物になってるから」 (*Ref:* `Giờ mẹ đang thành đối tượng nguy hiểm đấy.`)
   - **`M1_LLaMAFactory_LinearAvg`:** `Mẹ ơi, giờ mẹ đang trở thành một nhân vật nguy hiểm rồi.`
   - **`M3_DataForge_TSV_Surgery`:** `Mẹ nay đã trở thành đối tượng nguy hiểm rồi.`

**Cách đọc chỉ số:** `chrF++`/`BLEU` đo độ khớp bản dịch (`chrF++` nhạy ngữ nghĩa tiếng Việt hơn); `PPL` là độ bối rối đáp án (thấp = tốt); `SQL EM`/`Token F1` đo độ khớp tuyệt đối/từng phần; `Joint Harmonic`/`Retention` đo năng lực tổng hợp (`100%` = không quên, `>100%` = cộng hưởng vượt đơn nhiệm); `Anchor ΔPPL` kiểm tra an toàn kiến thức nền (`PASS` nếu `≤ +25%`). Xem thêm [`CHANGELOG.md#pillar-a-multi-task-benchmark`](CHANGELOG.md#pillar-a-multi-task-benchmark).

</details>

### Ví dụ nhanh · Vì sao Forge Impact chặn model trả lời đúng nhiều hơn?

Trong ví dụ mô phỏng, số câu đúng tăng từ **16 lên 19 / 24**. Có 5 câu tiến bộ **nhưng 2 câu từng đúng lại thành sai** (`8,33%` > ngưỡng `2%`), nên Forge Impact trả về **`FAIL`** — thử ngay không cần GPU hay tải mô hình.

[Đọc báo cáo trên GitHub](docs/CASE_STUDIES.md#sample) · [Tải HTML ngoại tuyến](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/docs/assets/forge-impact.html) · [Chạy 4 ví dụ](examples/case_studies/README.md)

---

## Vì sao chọn DataForge?

Cần **huấn luyện phân tán nhiều node GPU, Megatron/FSDP hoặc RLHF/GRPO quy mô lớn**? Dùng thẳng **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)**, **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)** hoặc **[TRL](https://github.com/huggingface/trl)**.

Cần đi trọn **tệp thô → dataset đã kiểm duyệt → LoRA / steering / sửa trọng số O(1)-RAM → cổng chặn hồi quy → xuất GGUF/HF** trên một máy cá nhân hoặc Google Colab? Đó chính là lý do **DataForge** tồn tại.

| Tiêu chí | `LLaMA-Factory` / `Axolotl` | Notebook `Unsloth` / Colab | `LM Studio` / `Ollama` | **DataForge** |
| :--- | :--- | :--- | :--- | :--- |
| **Tệp thô → Dataset sạch** | Mặc định cần JSONL/HF có sẵn | Tự viết cell parse từng bài | Chỉ suy luận | **Nhập liệu, QA, duyệt thủ công & lưu vết SQLite** |
| **Kích thước & Cài đặt** | Cây PyTorch/CUDA/Gradio nặng | Nhiều tab, dễ trôi trạng thái | App nhẹ nhưng không train | **App Tauri bản địa ~20 MB** (ML venv/Colab tách rời) |
| **Sửa & Gộp trọng số O(1)-RAM** | Gộp tuyến tính / train cơ bản | Hook thủ công, dễ tràn RAM | Chỉ chạy bản quantize | **Luồng `32 MiB` `.safetensors`, `TSV-M`/`TIES`/`DARE`, steering** |
| **Cổng chặn hồi quy ghép cặp** | Chủ yếu điểm trung bình | Tự viết notebook chấm | Không có | **Ma trận `2×2`, X-Ray, McNemar & mã thoát CI** |
| **Chuyển Local + Cloud** | Chủ yếu YAML/WebUI cố định | Chỉ cloud notebook | Chỉ cục bộ | **1 workspace: MLX / CUDA / MPS / SSH / Colab** |
| **Cho AI Agent vận hành** | WebUI / YAML cồng kềnh | Khó tự động hóa notebook | Ưu tiên GUI thủ công | **MCP bản địa (`--cli mcp`) + CLI `--json`** |

---

## Cài đặt

### Ứng dụng Desktop (`v1.5.1`)

Tải bản phát hành mới nhất tại [GitHub Releases (`latest`)](https://github.com/rikkurea-boop/DataForge/releases/latest) hoặc dùng liên kết trực tiếp khớp `pyproject.toml` (`1.5.1`):

| Nền tảng | Kiến trúc | Bộ cài / Tải trực tiếp (`v1.5.1`) | Lưu ý lần chạy đầu |
| :--- | :--- | :--- | :--- |
| **macOS** | Apple Silicon (`arm64`) | [`DataForge_1.5.1_aarch64.dmg`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_aarch64.dmg) | Ký ad-hoc — chuột phải `DataForge.app` → **Open** (hoặc `xattr -cr /Applications/DataForge.app`) |
| **Windows** | `x64` | [`DataForge_1.5.1_x64-setup.exe`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_x64-setup.exe) · [`DataForge_1.5.1_x64_en-US.msi`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_x64_en-US.msi) | Có sẵn WebView2 bootstrapper; nếu SmartScreen cảnh báo, chọn **More info → Run anyway** |
| **Linux** | `x64` (`amd64`) | [`DataForge_1.5.1_amd64.deb`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_amd64.deb) · [`DataForge_1.5.1_amd64.AppImage`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/DataForge_1.5.1_amd64.AppImage) | `.deb`: `sudo apt install ./DataForge_1.5.1_amd64.deb` · `.AppImage`: `chmod +x` (WebKitGTK 4.1) |

Kiểm tra toàn vẹn bản `v1.5.1` bằng [`SHA256SUMS.txt`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/SHA256SUMS.txt) và chữ ký [`SHA256SUMS.txt.minisig`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.5.1/SHA256SUMS.txt.minisig) (kèm SLSA build provenance). Luôn kiểm tra [`releases/latest`](https://github.com/rikkurea-boop/DataForge/releases/latest) để lấy bản Desktop mới nhất đã xuất bản.

### CLI & Gói Python (`dataforge-workbench` `1.5.1`)

Yêu cầu **Python 3.11+** (macOS, Linux, Windows):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install dataforge-workbench
dforge impact --help
```

Muốn cài từ mã nguồn, chạy `python -m pip install .` tại thư mục gốc repo. Để chạy GPU/MPS cục bộ trong `DataForge.app`, trỏ **Local Python Path** tới môi trường đã cài PyTorch, Transformers, PEFT, TRL và Safetensors.

<details>
<summary>Gói mở rộng tùy chọn (đọc PDF/DOCX, bóc băng Whisper, dịch NLLB)</summary>

Với gói đọc tài liệu, hãy chạy từ thư mục gốc repo. Bản Pillow đã ghim có bản sửa CVE-2026-137940 và cần trình biên dịch C cùng header JPEG và zlib; cài trực tiếp từ PyPI sẽ không tự nhận bản sửa này.

```bash
python -m pip install -r requirements-pillow.txt "dataforge-workbench[docling]"        # Đọc PDF/DOCX/PPTX
python -m pip install -r requirements-pillow.txt "dataforge-workbench[unstructured]"   # Bộ đọc dự phòng
python -m pip install "dataforge-workbench[asr]"            # Bóc băng Whisper cục bộ
python -m pip install "dataforge-workbench[nllb]"           # Dịch NLLB cục bộ
```

</details>

---

## Bắt đầu nhanh

Hai luồng dưới đây **độc lập nhau** — tệp ghi chú thô không đưa thẳng vào fine-tune SFT. Các tệp mẫu nằm trong [`examples/`](examples/README.md).

### Luồng A: Chuẩn bị & xuất ghi chú thô (`sample_notes.txt`)

```bash
dataforge init --workspace ./my-workspace
dataforge run --workspace ./my-workspace --source ./examples/sample_notes.txt --profile text
dataforge status --workspace ./my-workspace
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
```

**Kết quả:** `counts.accepted = 1`, `exports.train.record_count = 1`, `validation = 0`, `test = 0`. Đưa manifest văn bản thuần này vào `dataforge studio finetune` sẽ chủ động báo lỗi `DF812 INSTRUCTION_TARGET_MISSING` — hãy dùng **Luồng B** cho SFT.

### Luồng B: Nhập bộ cặp SFT & xuất notebook huấn luyện (`sample_sft_vi.jsonl`)

- **Ứng dụng Desktop:** **Dữ liệu → Nhập nhanh...** → `examples/sample_sft_vi.jsonl`
- **CLI bản Desktop:** `dforge studio pairs-import ./examples/sample_sft_vi.jsonl --workspace ./my-workspace` *(chỉ có trên binary Rust của Desktop, không có trong gói Python)*
- **API Python (dùng được khi chỉ cài PyPI):**

```bash
python -c "import json; from dataforge_workbench.studio.pairs import import_sft_pairs_file; print(json.dumps(import_sft_pairs_file('./my-workspace', './examples/sample_sft_vi.jsonl', task_type='classification'), ensure_ascii=False, indent=2))"
```

**Kết quả với `sample_sft_vi.jsonl`:** `accepted_count = 6`, `task_type = "classification"`, `label_counts = {"ky_thuat": 2, "tai_khoan": 2, "thanh_toan": 2}`, `split_counts = {"train": 6, "validation": 0, "test": 0}`, `eval_count = 0`, có cảnh báo `NO_EVAL_SPLIT` trong `qa_warnings`.

```bash
# Tùy chọn: đăng nhập Google OAuth Desktop cho Colab
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Huấn luyện bằng manifest SFT của Luồng B (KHÔNG dùng Luồng A)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest SFT_MANIFEST_ARTIFACT_ID \
  --execution-mode notebook_fallback

# Trích xuất steering vector đối lập
dataforge studio pairs-add \
  --workspace ./my-workspace \
  --trait concise \
  --prompt "Giải thích ngắn gọn KV cache." \
  --positive "Tóm tắt súc tích kèm công thức bộ nhớ." \
  --negative "Mở bài dài dòng lan man."

dataforge studio steer-extract \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --trait concise
```

Chạy mô hình GGUF đã xuất bằng Ollama (`ollama create my-model -f ./studio/exports/my-model.Modelfile && ollama run my-model`), hoặc nạp trực tiếp `hf_merged` bằng `mlx_lm` / `ct2-transformers-converter`.

---

## Có gì mới ở `v1.5.1`

- **Tự chủ Sandbox ngoại tuyến cho Paper2Exec:** Chính sách `sandbox_auto` (`allow_network=False`) được con người cấp phép và ký HMAC-SHA256 qua nút gạt Desktop hoặc CLI (`autonomy-get` / `autonomy-set`), chạy `unittest` thật trong OS sandbox ngoại tuyến, thu hồi fail-closed, tự ký biên lai và thăng hạng `SPEC_LOCKED → VERIFIED`, MCP chỉ đọc `autonomy_status`, và Paper2Skill `--overwrite` kèm số lượng kiểm thử đạt.
- **Hoàn thiện Desktop UI v3/v4 & Cài đặt hợp nhất:** Hợp nhất 5 tab `UnifiedSettingsPage`, thêm `ModelsHubPage`, nâng cấp `ProLabsPage` 3 tab, căn chỉnh bảng 5 cột `RunHistory` và lưới `ForkTree` nền tối, đồng bộ theme Light/Dark/Warm Forge, cân bằng chế độ Đơn giản / Chuyên sâu và cập nhật hơn 219 chuỗi EN/VI.
- **Sửa lỗi Paper2Exec, Paper2Skill & MCP:** Khắc phục 7 lỗi QA thực tế (MCP/ingest/decision/compatibility), sửa nạp thư mục `local_repo`, sửa import test tham chiếu, ô quyết định, tiêu đề và trích dẫn đa nguồn của Paper2Skill, cùng tăng độ ổn định CI.

### Trước đó ở `v1.5.0`

- **Chế độ Đơn giản / Chế độ Chuyên sâu (Simple / Pro Mode):** Chuyển nhanh giữa giao diện tối giản cho tác vụ phổ biến và chế độ Chuyên sâu đầy đủ (18 siêu tham số fine-tune, lượng tử hóa nâng cao, tách Dense → MoE và thiết kế định dạng tùy chỉnh).
- **Chuyển đổi định dạng Model đa năng & Học công thức nén (Recipe Learner):** Hỗ trợ chuyển đổi **GGUF** (kèm dynamic `--tensor-type`), **MLX** (kèm mixed-bit `quant_predicate`), **gộp LoRA → SafeTensors**, **INT8 / NF4 / FP8**, **ONNX / CoreML**, **Diffusion FP8**, **AWQ / GPTQ / EXL2** và **Dense → MoE** (cảnh báo `NEEDS_HEALING`). Tích hợp **Recipe Learner** thuần stdlib (đọc header GGUF v2/v3, MLX/HF config, README) và **DequantizeBridge** (chốt Auto Up-bit chống lượng tử hóa kép).
  - *Đo thực tế trên `Qwen2.5-0.5B-Instruct` (BF16):* GGUF Dynamic Q4 (`unsloth_dynamic_q4`) giảm **65%** suy giảm PPL so với `Q4_K_M` (`+0.99%` vs. `+2.83%`); MLX Mixed-Bit HQ giảm **52%** độ lệch KL so với 4-bit đồng nhất (`0.2009` vs. `0.4203`); `qint8_g64` giảm **46.86%** dung lượng layer `q_proj` (`cosine = 0.999975`, `rmse = 0.000469`).
- **Model Format SDK v1 (Mở rộng khai báo & cách ly an toàn):**
  - Container lossless `indexed_v1` căn hàng khối, index SHA-256 cuối tệp và khôi phục luồng SafeTensors đã kiểm chứng.
  - Python SDK thuần + bộ test conformance + adapter mẫu `DFX2` (file model không thể tự đăng ký mã thực thi).
  - Worker subprocess cô lập (`python -I`, ghim SHA-256, timeout/quota/`setrlimit`, khóa đường dẫn trong workspace).
  - Đồng bộ CLI (`dataforge convert format-*`), MCP dưới `dataforge_eval` (18 công cụ mặc định: 17 công cụ lõi + `dataforge_research`), **Trình thiết kế định dạng Desktop** (khớp theme Light/Dark/Amber) và bộ chọn ứng viên **Pareto** theo ngân sách.

### Trước đó ở `v1.4.1`

- **Khép kín Behavior Lab ↔ Forge Impact:** Nhập hàng loạt 1 giao dịch, thu hồi duyệt lưu DB, bàn giao SFT/DPO/ORPO không rò rỉ holdout, 3 bộ đếm bấm được **Sửa được / Hỏng thêm / Chưa kiểm tra**, huy hiệu `score_source`, chặn đổi bản, hoàn tác và đưa lỗi về Behavior Lab.
- **Minh bạch thực thi & đánh giá:** Tách 9 công thức `plan_only`, bổ sung `llm.sft_rslora.v1` (`experimental_opt_in`, chờ GPU thật), sửa lỗi nDCG trùng & kiểu `bool` GRPO và nghiệm thu 3 chiều (`structure_status` / `reload_status` / `inference_status`).
- **An toàn & chẩn đoán:** `AutoRepair` nguyên tử kèm SHA-256, bản sao cô lập `MergeKit Preview`, lọc bí mật `notebook_sync`, chẩn đoán `llama-server` đã lọc dữ liệu riêng tư và bổ sung `examples/reproduce_pillar_a_stats.py`.

Xem chi tiết tại [`CHANGELOG.md`](CHANGELOG.md) và bằng chứng phần cứng tại [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md).

---

## Mức sẵn sàng, Build & Bảo mật

| Mức | Phạm vi |
| --- | --- |
| **Stable** | Khởi tạo workspace, nhập văn bản, QA/xuất dataset, chấm quy tắc Eval Lab ngoại tuyến |
| **Beta** | Desktop, MCP (`--cli mcp`, 18 công cụ mặc định [17 công cụ lõi + `dataforge_research`] phủ **108 Live IPC RPC** / 109 phương thức gồm `shutdown`), Hub, Local Serving (GGUF/HTTP), ước tính VRAM, preset, LoRA văn bản (SFT/DPO/ORPO), MLX, CUDA, SSH, Colab, Forge Impact, xuất GGUF/HF |
| **Experimental** | VLM, Whisper LoRA (CUDA Preview), steering, chỉnh trọng số, quét hệ số LoRA, `llm.sft_rslora.v1` |

- **Bảo mật & Riêng tư:** Token OAuth chỉ nằm ở `<workspace>/.secrets/` (`0600`) và tự ẩn khỏi log; kết nối thẳng Colab cá nhân và tự tắt VM; runner bắt buộc `use_safetensors=True` và `trust_remote_code=False`; Desktop chỉ đóng gói thuần stdlib Python.
- **Build từ mã nguồn** (Node.js, Rust, Python 3.12.14 — xem [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)):
  `cd apps/desktop && npm ci && python3 scripts/bootstrap_sidecar_build_env.py && npm run build:release`

---

## Tài liệu & Giấy phép

- [Bộ mẫu (`examples/`)](examples/README.md) · [Case study Forge Impact](docs/CASE_STUDIES.md)
- [Hướng dẫn máy chủ MCP (`docs/mcp.md`)](docs/mcp.md) *(binary Rust `--cli mcp`, không có trong gói Python)*
- [Ổn định & Hợp đồng (`docs/STABILITY.md`)](docs/STABILITY.md) · [Ma trận hỗ trợ (`docs/SUPPORT_MATRIX.md`)](docs/SUPPORT_MATRIX.md) · [Hướng dẫn phát hành Desktop](docs/DESKTOP_RELEASE.md)
- [Lộ trình](docs/ROADMAP.md) · [Thảo luận](https://github.com/rikkurea-boop/DataForge/discussions) · [Nhật ký thay đổi](CHANGELOG.md) · [Đóng góp](CONTRIBUTING.md) · [Quy tắc ứng xử](CODE_OF_CONDUCT.md) · [Chính sách bảo mật](SECURITY.md)
- Phát hành theo giấy phép [Apache License 2.0](LICENSE)
