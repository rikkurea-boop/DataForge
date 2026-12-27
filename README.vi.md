[English](README.md) · [Tiếng Việt](README.vi.md)

# DataForge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/rikkurea-boop/DataForge?color=brightgreen)](https://github.com/rikkurea-boop/DataForge/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![Desktop](https://img.shields.io/badge/Desktop-macOS%20%7C%20Windows%20%7C%20Linux-black.svg)](docs/DESKTOP_RELEASE.md)

**DataForge** là bàn làm việc ưu tiên chạy cục bộ xoay quanh bốn trụ cột gắn kết chặt chẽ: **Chuẩn bị dữ liệu & Behavior Lab**, **Fine-Tune & Phẫu thuật trọng số O(1)-RAM (Model Studio)**, **Forge Impact** (kiểm chứng ghép cặp & cổng chặn hồi quy) và **Paper2Exec** (biên dịch bài báo nghiên cứu thành thực nghiệm được kiểm chứng trong sandbox). Đi trọn từ tệp thô đến mô hình GGUF hoặc Hugging Face ngay trên máy cá nhân hoặc Google Colab.

### Có gì mới ở bản `v1.4.1` (Mới nhất)

- **Đóng vòng kiểm chứng mô hình & chốt an toàn:** Nâng cấp Behavior Lab (tách `saved_answer_diff` và `model_rerun`, nhập hàng loạt 1 giao dịch, thu hồi duyệt lưu DB, bàn giao trực tiếp SFT/DPO/ORPO sang Model Studio không rò rỉ holdout) và Forge Impact (3 bộ đếm bấm được **Sửa được / Hỏng thêm / Chưa kiểm tra**, huy hiệu nguồn điểm `live_eval` / `machine_run` / `user_imported`, chặn đổi bản khi điểm cũ/sai SHA-256/nhiễu, giữ bản cũ để hoàn tác và đưa lỗi về Behavior Lab).
- **Minh bạch thực thi & độ tin cậy đánh giá:** Tách 9 kịch bản chỉ tạo kế hoạch (`plan_only`) khỏi bộ thực thi thật, bổ sung bộ thực thi tùy chọn `llm.sft_rslora.v1` (`experimental_opt_in`, chờ kiểm chứng GPU thật), xóa mâu thuẫn `ga`+`planned`, sửa lạm phát nDCG khi trùng tài liệu, kiểm tra chặt kiểu `bool` cho GRPO, trả `INCONCLUSIVE` khi Video QA/TTS/Diffusion thiếu dữ liệu và kiểm chứng 3 chiều (`structure_status` / `reload_status` / `inference_status`).
- **An toàn dữ liệu, chẩn đoán & tái lập:** Khóa `AutoRepair` kèm SHA-256 và thay thế nguyên tử, tách thư mục bản sao và băm theo luồng trong `MergeKit Preview`, sửa lỗi literal JSON và lọc bí mật trong `notebook_sync`, hiện chẩn đoán `llama-server` đã lọc dữ liệu riêng tư cùng tách độ trễ nạp/yêu cầu đầu/yêu cầu sau khỏi chất lượng, đồng bộ liên kết tải `README`, mở rộng CI tự thu thập (`+737` kiểm thử) và bổ sung `examples/reproduce_pillar_a_stats.py`.

Xem [CHANGELOG.md](CHANGELOG.md) để theo dõi chi tiết, [Ma trận hỗ trợ](docs/SUPPORT_MATRIX.md) để xem bằng chứng phần cứng, và [Bản phát hành mới nhất trên GitHub](https://github.com/rikkurea-boop/DataForge/releases/latest) để tải bộ cài cho macOS, Windows và Linux.

### Forge Impact · Mô hình trả lời đúng nhiều hơn, sao vẫn bị chặn?

Trong ví dụ mô phỏng, số câu đúng tăng từ **16 lên 19 trên 24 câu**. Có 5 câu tiến bộ nhưng 2 câu từng đúng lại thành sai. Tỷ lệ này là **8,33%**, vượt ngưỡng 2% nên Forge Impact trả về **FAIL**. Bạn có thể xem kết quả mà không cần GPU hay tải mô hình.

[Đọc báo cáo ngay trên GitHub](docs/CASE_STUDIES.md#sample) · [Tải HTML để mở ngoại tuyến](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/docs/assets/forge-impact.html) · [Chạy ví dụ](examples/case_studies/README.md)

[Bản phát hành mới nhất](https://github.com/rikkurea-boop/DataForge/releases/latest) · [Lộ trình (`ROADMAP.md`)](docs/ROADMAP.md) · [Hướng dẫn MCP](docs/mcp.md) · [Thảo luận (`Discussions`)](https://github.com/rikkurea-boop/DataForge/discussions) · [Ổn định & Hợp đồng](docs/STABILITY.md) · [Ma trận hỗ trợ](docs/SUPPORT_MATRIX.md) · [Hướng dẫn build Desktop](docs/DESKTOP_RELEASE.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/screenshot-paper2exec-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/screenshot-eval-light.png">
    <img alt="DataForge Desktop — Giao diện Terminal-Hybrid (Paper2Exec, Model Studio, Local AI &amp; Forge Impact)" src="docs/assets/screenshot-paper2exec-dark.png" width="100%">
  </picture>
</p>

<details open>
<summary>Giao diện Desktop (`Terminal-Hybrid UI` · Paper2Exec, Model Studio, Local AI &amp; Forge Impact)</summary>

| Paper2Exec · Nạp bài báo đa nguồn &amp; MCP/CLI (Dark) | Model Studio · LoRA/QLoRA &amp; Cloud GPU (Dark) |
| :---: | :---: |
| ![DataForge Paper2Exec Dark](docs/assets/screenshot-paper2exec-dark.png) | ![DataForge Model Studio Dark](docs/assets/screenshot-studio-dark.png) |

| Local AI · Khung chat &amp; Model Rail (Dark) | Forge Impact · X-Ray &amp; Cổng hồi quy (Light) |
| :---: | :---: |
| ![DataForge Local AI Dark](docs/assets/screenshot-local-serve-dark.png) | ![DataForge Forge Impact Light](docs/assets/screenshot-eval-light.png) |

</details>

---

## Bốn trụ cột cốt lõi

DataForge vận hành thành một vòng khép kín: **làm sạch dữ liệu → fine-tune & chỉnh sửa trọng số → kiểm chứng tác động ghép cặp → tái lập ý tưởng nghiên cứu an toàn**.

### 1. Model Studio · Fine-Tuning (`SFT / DPO / ORPO · LoRA / QLoRA`)

Fine-tuning là trọng tâm hàng đầu của DataForge — giúp bạn chạy các phiên huấn luyện tái lập được trên laptop, GPU cục bộ, máy chủ SSH hoặc Google Colab cá nhân mà không phải vật lộn với file YAML dài dòng hay môi trường Conda mong manh:

- **Pro Training Engine 2 tầng (Nhanh / Chuyên sâu):** Bắt đầu nhanh hoặc tinh chỉnh **18 siêu tham số Pro** (`ProTrainingConfig`) — gồm `lora_alpha`, `lora_dropout`, bộ điều tốc (`linear`, `cosine`, `cosine_with_restarts`, `polynomial`, `constant`, `constant_with_warmup`), optimizer (`adamw_8bit`, `paged_adamw_8bit`, `adamw_torch`, `adamw_torch_fused`, `adafactor`, `sgd`), lượng tử hóa (`none`, `4bit`, `8bit`), gradient checkpointing (`off`, `standard`, `unsloth`), `neftune_noise_alpha`, `eval_steps`, early stopping và nhóm layer mục tiêu (`auto`, `all_linear`, `attention_only`, `attention_mlp`).
- **Ước lượng VRAM trước khi chạy & Preset có phiên bản:** Đánh giá bộ nhớ ở chế độ chỉ đọc trước khi huấn luyện, xuất/nhập preset JSON bất biến (`dataforge.training_preset.v1`) và đối chiếu tái lập bằng digest kế hoạch cố định.
- **Tính toán lai (Local / MLX / SSH / Colab):** Chạy cục bộ trên **Apple Silicon MLX** (`mlx-lm>=0.32.0`), MPS, CUDA hoặc CPU; đẩy sang **GPU SSH từ xa**; hoặc huấn luyện trên **Google Colab** qua OAuth 2.0 / tệp `.ipynb` kèm khôi phục checkpoint và thứ tự GPU dự phòng.
- **Contrastive Steering & Behavior Lab:** Thu thập cặp đối lập, trích xuất steering vector, soi neuron, tách biệt `saved_answer_diff` và `model_rerun`, rồi chuyển thẳng bộ mẫu **SFT / DPO / ORPO** đã duyệt sang Model Studio (chặn rò rỉ tập holdout).
- **Minh bạch phạm vi hỗ trợ:** LoRA/QLoRA cho văn bản (`SFT`, `DPO`, `ORPO`) chạy thật trên các backend được hỗ trợ; `vlm.trl_sft.v1` và `audio.whisper_lora.v1` là **CUDA Preview** (đã có bằng chứng reload trên Windows `x64`); `llm.sft_rslora.v1` ở mức `experimental_opt_in` (đã kiểm thử giả lập, chờ chạy GPU thật); 9 công thức nâng cao/đa phương thức khác hiện là `plan_only`. Xem [`docs/SUPPORT_MATRIX.md`](docs/SUPPORT_MATRIX.md).

### 2. Phẫu thuật trọng số & Gộp đa Adapter (`O(1)-RAM`)

Không dừng ở fine-tune, DataForge coi trọng số mô hình là tài sản có thể kiểm tra và chỉnh sửa trực tiếp trên checkpoint `.safetensors` chia mảnh **mà không cần nạp toàn bộ mô hình vào RAM**:

- **Phẫu thuật theo luồng ngoài RAM (`32 MiB` mỗi khối):** Đọc và chỉnh sửa checkpoint `.safetensors` theo từng shard (tự chuyển về khối `256 KiB` thuần stdlib khi không có NumPy), giữ mức RAM phẳng ngay cả với mô hình lớn.
- **Thao tác chỉnh sửa & điều hướng chuyên sâu:** Kiểm tra và sửa trọng số base/adapter (`weights_inspect`, `weights_edit`, `weights_stream_bake`), sửa steering vector (`vector_inspect`, `vector_edit`), **trực giao hóa không gian con & attention head** kèm khôi phục chuẩn dòng (`orthogonalize_subspace_matrix`, `orthogonalize_attention_heads`) và giảm hạng **LASER** kết hợp quét Pareto.
- **Gộp đa Adapter giảm xung đột:** Hợp nhất các LoRA cạnh tranh bằng **`TSV-M`** (polar whitening + Super-Weight Guard + Eval Lab calib Pareto sweep), **`ISO-C`**, **`TIES`** và **`DARE`** rescaling — kèm bản sao cô lập `MergeKit Preview` và băm SHA-256 theo luồng.
- **Bằng chứng thực nghiệm:** Xem ngay phần **Benchmark Pillar A** phía dưới — nơi `TSV-M` Weight Surgery đạt **`101.18%` Joint Gain Retention** và vượt trội có ý nghĩa thống kê cả `LinearAvg`/`LinearSum` của LLaMA-Factory (**+8.5 / +5.5 điểm %** SQL Exact Match, `McNemar p < 0.02`).

### 3. Forge Impact · Kiểm chứng ghép cặp & Cổng chặn hồi quy

Điểm trung bình tăng vẫn có thể che giấu các câu bị hỏng thêm. **Forge Impact** chấm trên *cùng một tập* holdout trước và sau mỗi lần fine-tune, gộp trọng số, quét hệ số LoRA hay lượng tử hóa, rồi tự động chặn phát hành nếu vượt ngưỡng hồi quy:

- **Trọn bộ pipeline kiểm chứng (`dforge impact`):** `list`, `import`, `xray`, `eval-ingest`, `eval-run`, `calibrate-aa`, `compare`, `gate`, `report` và `sweep`.
- **Ma trận ghép cặp 2×2 & Kiểm định thống kê thật:** Theo dõi từng mẫu qua `pass→pass`, `fail→pass`, `pass→fail`, `fail→fail`; tính **McNemar p-value**, **khoảng tin cậy bootstrap 95%**, gom cụm theo `source_group_id` và **hiệu chuẩn dải nhiễu A/A** để không duyệt nhầm cải thiện do ngẫu nhiên.
- **Model X-Ray & Quét hệ số LoRA:** Soi số lượng tensor và lỗi `NaN`/`Inf` trên base/adapter/GGUF, quét scale LoRA (tự đánh dấu `STALE` cho kết quả cũ) và khóa đúng SHA-256 tệp định phát hành.
- **Vòng lặp khép kín & Chốt an toàn (`v1.4.1`):** Giao diện Desktop bổ sung 3 bộ đếm bấm được **Sửa được / Hỏng thêm / Chưa kiểm tra**, huy hiệu nguồn điểm `live_eval` / `machine_run` / `user_imported`, chặn đổi bản khi điểm cũ/sai SHA-256/thiếu holdout/nằm trong dải nhiễu, giữ `previous_artifact_ref` để hoàn tác và đưa lỗi về Behavior Lab.
- **Báo cáo ngoại tuyến & Mã thoát CI:** Xuất báo cáo HTML/JSON đã lọc bí mật kèm mã thoát cố định (`0` = `PASS`, `1` = `FAIL`, `2` = `INCONCLUSIVE`) cho pipeline phát hành tự động.
- **Thử ngay không cần GPU:** Trong ví dụ mô phỏng `16 → 19 / 24` ở trên, dù thêm 5 câu đúng nhưng có 2 câu từng đúng thành sai (**8,33% > ngưỡng 2%** → **`FAIL`**). Xem [bộ 4 case study](examples/case_studies/README.md) hoặc [báo cáo mẫu trên GitHub](docs/CASE_STUDIES.md#sample).

### 4. Paper2Exec · Từ bài báo nghiên cứu đến thực nghiệm được kiểm chứng

**Paper2Exec** biến bài báo nghiên cứu (PDF, kho LaTeX/archive, URL hoặc repository mã nguồn) thành các thực nghiệm có cấu trúc và tái lập được — đồng thời **tách cứng Lớp Biên dịch (AI Agent ngoài qua MCP/CLI) khỏi Lớp Thực thi (OS Sandbox fail-closed)**.

- **Không bao giờ tự chạy mã khi nhập gói:** PDF, archive TeX và repo được phân tích ngoại tuyến như dữ liệu không tin cậy. Mọi mẫu lệnh nguy hiểm (lệnh xóa phá hủy, `pip install`, `eval`/`exec`, prompt injection) đều bị gắn cờ và chặn tự thực thi.
- **Quy trình 4 bước trên Desktop (`schema v2.0`):**
  1. **Kết nối Agent:** Gắn Claude Desktop, Cursor, Codex hoặc terminal Agent CLI tích hợp qua `dataforge-desktop --cli mcp --profile paper2exec` (hoặc CLI).
  2. **Xem nhận định & công thức:** Đối chiếu từng nhận định, trích đoạn bằng chứng, neo toán học (math anchor), liên kết ký hiệu, sổ giả định & mâu thuẫn, mức độ trung thực nguồn và rẽ nhánh giả thuyết không mất lịch sử.
  3. **Phê duyệt & Chạy Sandbox:** Không lệnh nào chạy cho đến khi con người duyệt rõ ràng gói đã biên dịch; bản được duyệt chạy trong OS Sandbox với giới hạn tài nguyên/thời gian cùng kiểm chứng hình thức & smoke check.
  4. **Model Studio / Xuất bản (tùy chọn):** Xuất gói **Paper2Skill** mang theo đầy đủ trích dẫn và giấy phép, hoặc chuyển tiếp cấu hình đã xác minh sang **Model Studio** (`local_mps`, `local_ssh`, `colab`, `kaggle`).
- **Minh bạch phạm vi:** Bộ đọc ngoại tuyến, mô phỏng tất định, rẽ nhánh và chốt phê duyệt chạy sẵn ngay hôm nay; việc biên dịch bài báo ngoài mới dựa trên AI Agent bạn kết nối cùng bước duyệt thủ công (xem hướng dẫn cấu hình Paper2Exec MCP tại [`docs/mcp.md`](docs/mcp.md)).

---

## Benchmark: Phẫu thuật trọng số vs. LLaMA-Factory (Pillar A)

**Kết luận chính:** Trên bài toán gộp 2 adapter LoRA đối kháng (**Dịch Nhật → Việt** + **Text-to-SQL**) trên `Qwen/Qwen3-4B-Instruct-2507` (NVIDIA A100-SXM4-40GB, tách rạch ròi không rò rỉ dữ liệu `train`/`calib`/`test`), **`M3_DataForge_TSV_Surgery`** (`TSV-M` polar whitening + Super-Weight Guard + Eval Lab Calib Pareto Sweep, `best_alpha = 0.90`) đạt **`101.18%` Joint Gain Retention** và **vượt trội có ý nghĩa thống kê** cả hai phương pháp gộp chuẩn của LLaMA-Factory:

- **SQL Exact Match:** **`80.5%`** vs. `72.0%` (`LinearAvg`, **+8.5 điểm %**, `McNemar p = 0.0033`) và `75.0%` (`LinearSum`, **+5.5 điểm %**, `McNemar p = 0.0127`).
- **Dịch JA→VI (`chrF++` / `BLEU`):** **`28.404 / 10.606`** vs. `27.990 / 9.857` (`LinearAvg`) và `27.377 / 8.922` (`LinearSum`).
- **Joint Harmonic Score & An toàn:** **`41.992`** (cao nhất toàn bảng, vượt cả 2 bản chuyên biệt đơn nhiệm) với **`-14.45%` Anchor ΔPPL** (`Gate: PASS`).

### 1. Thiết lập Thực nghiệm (Zero-Leakage)

- **Model nền:** `Qwen/Qwen3-4B-Instruct-2507` (`bf16`, LoRA `r=16`, `lora_alpha=32`, 7 target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Tác vụ 1 (JA→VI — dữ liệu 20 stream thực tế):** `16,872` train (streams 1–14), `64` calib (streams 15–17), `200` test (streams 18–20). Train `Adapter_A_JA2VI` (`400` steps, `424.9s`).
- **Tác vụ 2 (Text-to-SQL — `b-mc2/sql-create-context`):** `8,000` train, `64` calib, `200` test (tách rạch ròi theo index). Train `Adapter_B_SQL` (`350` steps, `371.3s`).
- **Tập neo nền (`Base Anchor`):** `48` câu chuẩn đo tổn thương nền (`ΔPPL_base ≤ +25%`).
- **Thời gian phẫu thuật gộp trọng số (`TSV-M` + `TIES` toàn bộ layer):** `22.12s`.

### 2. Bảng So Sánh Toàn Diện (7 Nhánh Đối Chứng)

> **Quy ước nhanh:** `↑` = **Càng cao càng tốt** · `↓` = **Càng thấp càng tốt**

| Nhánh đối chứng | JA chrF++ `↑` | JA BLEU `↑` | JA PPL `↓` | SQL Exact Match `↑` | SQL Token F1 `↑` | SQL PPL `↓` | Joint Harmonic `↑` | Joint Retention `↑` | Anchor ΔPPL `↓` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Base` (Mô hình gốc) | 25.243 | 7.834 | 82.19 | 3.5% | 0.7749 | 8.58 | 6.148 | 0.00% | 0.00% | PASS |
| `M_Spec_JA2VI` (Chuyên dịch) | 28.351 | 11.205 | 6.27 | 3.5% | 0.7802 | 1.63 | 6.231 | 50.00% | -15.14% | PASS |
| `M_Spec_SQL` (Chuyên SQL) | 24.787 | 6.843 | 18.99 | 80.0% | 0.9807 | 1.03 | 37.847 | 42.66% | -9.29% | PASS |
| `M1_LLaMAFactory_LinearAvg` (0.5A + 0.5B) | 27.990 | 9.857 | 7.03 | 72.0% | 0.9693 | 1.05 | 40.309 | 88.96% | -12.94% | PASS |
| `M1b_LLaMAFactory_LinearSum` (1.0A + 1.0B) | 27.377 | 8.922 | 6.32 | 75.0% | 0.9750 | 1.04 | 40.112 | 81.06% | -17.05% | PASS |
| **`M3_DataForge_TSV_Surgery`** (TSV-M, α=0.90) | **28.404** | **10.606** | 6.43 | **80.5%** | **0.9817** | **1.03** | **41.992** | **101.18%** | -14.45% | PASS |
| `M3b_DataForge_TIES_Surgery` (TIES, α=1.20) | 27.821 | 10.312 | **6.27** | 75.5% | 0.9763 | 1.04 | 40.660 | 88.53% | -16.80% | PASS |

**Chú thích cách đọc chỉ số:**
- **`JA chrF++ ↑` & `JA BLEU ↑`:** Độ khớp bản dịch Nhật→Việt (`chrF++` nhạy ngữ nghĩa tiếng Việt hơn `BLEU`).
- **`JA PPL ↓` & `SQL PPL ↓`:** Độ bối rối (Perplexity) trên câu đáp án chuẩn (càng thấp = model càng tự tin, trôi chảy).
- **`SQL Exact Match ↑` & `SQL Token F1 ↑`:** Tỷ lệ sinh câu lệnh SQL khớp **100%** và độ khớp từng từ khóa/cột (`0`–`1`).
- **`Joint Harmonic ↑` & `Joint Retention ↑`:** Trung bình điều hòa & tỷ lệ giữ phần năng lực tăng thêm của cả 2 kỹ năng (`100%` = không quên kỹ năng nào; `>100%` = vượt bản đơn nhiệm).
- **`Anchor ΔPPL ↓` & `Gate`:** Biến động độ bối rối trên 48 câu tiếng Anh tổng quát (`PASS` nếu `≤ +25%`, chặn tình trạng hỏng kiến thức nền).

### 3. Kiểm Định Thống Kê Ghép Cặp (`n = 200` mỗi tác vụ)

| So sánh | SQL EM Thắng / Thua `↑` | McNemar p-value `↓` | SQL Token F1 Δ `↑` (95% CI) | JA chrF++ Δ `↑` (95% CI) |
| :--- | :---: | :---: | :---: | :---: |
| **`M3_DataForge_TSV_Surgery` vs `M1_LLaMAFactory_LinearAvg`** | **24 / 7** | **`0.003327`** (p < 0.005) | **+0.0124** `[+0.0047, +0.0210]` | +0.248 `[-1.945, +2.422]` |
| **`M3_DataForge_TSV_Surgery` vs `M1b_LLaMAFactory_LinearSum`** | **14 / 3** | **`0.012726`** (p < 0.02) | **+0.0067** `[+0.0021, +0.0119]` | +0.842 `[-1.502, +3.193]` |
| `M3b_DataForge_TIES_Surgery` vs `M1_LLaMAFactory_LinearAvg` | 11 / 4 | `0.118469` | +0.0070 `[+0.0011, +0.0137]` | -0.165 `[-2.440, +1.930]` |
| `M3b_DataForge_TIES_Surgery` vs `M1b_LLaMAFactory_LinearSum` | 7 / 6 | `1.0` | +0.0014 `[-0.0041, +0.0066]` | +0.430 `[-1.681, +2.567]` |

> **Cách đọc bảng kiểm định:** `McNemar p-value < 0.05` nghĩa là chiến thắng của DataForge là **thật về mặt thống kê**, không phải do ăn may ngẫu nhiên; `95% CI` nằm hoàn toàn phía trên `0` khẳng định mức cải thiện ổn định.

### 4. Mẫu Đầu Ra Thực Tế (`LinearAvg` vs. `DataForge TSV-M`)

1. **Text-to-SQL (`LinearAvg` tự chế thêm hàm `COUNT`, `TSV-M` giữ chuẩn tuyệt đối):**
   - **Q:** *how many match points rotherham lose*
   - **Gold:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT COUNT(match_points) FROM table_27987767_2 WHERE losers = "Rotherham"` *(Sai — thêm COUNT)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT match_points FROM table_27987767_2 WHERE losers = "Rotherham"` *(Chính xác)*
2. **Text-to-SQL (`LinearAvg` làm rơi dấu nháy chuỗi `"1963"`, `TSV-M` giữ đúng kiểu schema):**
   - **Q:** *What's the sum of points for the 1963 season when there are more than 30 games?*
   - **Gold:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30`
   - **`M1_LLaMAFactory_LinearAvg`:** `SELECT SUM(points) FROM table_name_8 WHERE season = 1963 AND games > 30` *(Sai kiểu chuỗi)*
   - **`M3_DataForge_TSV_Surgery`:** `SELECT SUM(points) FROM table_name_8 WHERE season = "1963" AND games > 30` *(Chính xác)*
3. **JA→VI (37 câu `TSV-M` vượt `LinearAvg` > 10 điểm `chrF++`):**
   - **JP:** 「ママ今危険人物になってるから」 (*Ref:* `Giờ mẹ đang thành đối tượng nguy hiểm đấy.`)
   - **`M1_LLaMAFactory_LinearAvg`:** `Mẹ ơi, giờ mẹ đang trở thành một nhân vật nguy hiểm rồi.`
   - **`M3_DataForge_TSV_Surgery`:** `Mẹ nay đã trở thành đối tượng nguy hiểm rồi.`

Xem thêm bối cảnh phát hành tại [`CHANGELOG.md#pillar-a-multi-task-benchmark`](CHANGELOG.md#pillar-a-multi-task-benchmark).

---

## Tính năng chính

Các nhãn dưới đây mô tả mức sẵn sàng của DataForge `1.4.x` (phiên bản repo hiện tại: `1.4.1`). Các giao diện CLI, Live IPC, MCP và schema `.v1` được khóa theo chính sách SemVer tại [`docs/STABILITY.md`](docs/STABILITY.md).

| Mức | Phạm vi | Cách sử dụng |
| --- | --- | --- |
| Stable | Khởi tạo workspace, nhập văn bản, kiểm tra và xuất dữ liệu, chấm theo quy tắc ngoại tuyến | Có thể thử với dữ liệu mẫu mà không cần GPU. |
| Beta | Desktop, CLI nâng cao, MCP, Hub, Local Serving (GGUF / cổng HTTP loopback), ước tính bộ nhớ (SFT/DPO/ORPO), preset, LoRA cho văn bản, MLX, CUDA, SSH, Colab, Forge Impact, xuất GGUF/HF | Kiểm tra trên máy đích và nạp lại đúng tệp đã xuất. |
| Experimental | VLM, Whisper LoRA, steering, chỉnh trọng số, quét hệ số LoRA | Dùng bản sao và kiểm tra độc lập trước khi sử dụng kết quả. |

- **Chuẩn bị dữ liệu:** Nhập văn bản, Markdown, phụ đề, tài liệu hoặc tệp SFT (`.jsonl`, `.csv`, `.tsv`), kiểm tra chất lượng, duyệt thủ công và xuất tập huấn luyện sạch.
- **Chạy linh hoạt Local, MLX, SSH & Colab:** Thực thi trực tiếp trên phần cứng cá nhân (**Apple Silicon MLX**, MPS, CUDA, CPU), qua **SSH GPU từ xa**, hoặc **Google Colab** qua OAuth 2.0 và tệp `.ipynb`.
- **Pro Training Engine & điều hướng mô hình:** Tùy biến **18 siêu tham số Pro** (`ProTrainingConfig`), ước lượng VRAM trước khi chạy (**Pre-flight VRAM Estimator** chỉ đọc), xuất/nhập preset JSON bất biến có phiên bản (`dataforge.training_preset.v1`), và huấn luyện LoRA/QLoRA (**SFT, DPO, ORPO**) qua **giao diện Desktop 2 tầng Nhanh/Chuyên sâu** với digest kế hoạch nhất quán trên CausalLM, Seq2Seq, **Apple Silicon MLX** (`mlx-lm>=0.32.0`) và **Google Colab** (kèm khôi phục checkpoint khi fallback GPU) — song song trích xuất steering vector và soi neuron.
- **Hugging Face Hub & bảo mật 4 lớp:** Tìm kiếm, ghim commit SHA 40 ký tự, quét an toàn chuỗi cung ứng trước khi tải/đẩy mô hình, lưu bí mật qua OS Keychain và cô lập tiến trình bằng sandbox nhân hệ điều hành.
- **Chỉnh sửa trọng số tiết kiệm RAM:** Xử lý trực tiếp checkpoint `.safetensors` chia mảnh theo từng shard mà không cần nạp toàn bộ mô hình vào RAM.
- **Đánh giá & xuất mô hình:** Chấm **Eval Lab theo bộ quy tắc ngoại tuyến 17 loại** (gồm 4 lớp chấm **Tool-Call**, `word_count` theo khoảng và chỉ số **WER / CER** thuần stdlib `max_wer`, `max_cer`), đối chiếu diff đa lượt chạy, so sánh đầu ra theo lô prompt và xuất trực tiếp sang **GGUF** (Ollama, `llama.cpp`) hoặc **HuggingFace Merged** (MLX, CTranslate2).
- **Nhân nhẹ không phụ thuộc nặng:** Phần lõi và sidecar desktop chỉ dùng thư viện chuẩn Python; các thư viện ML nặng nằm tách biệt trong môi trường Python ngoài hoặc trên Colab.
- **Đa phương thức VLM, Whisper LoRA & Máy chủ MCP bản địa:** Quản lý bundle đa phương thức và bundle `audio_stt` kiểm tra chặt cấu trúc container (`studio/bundles.py`), trình biên dịch công thức Apache-2.0 `vlm.trl_sft.v1` và **`audio.whisper_lora.v1` (Whisper LoRA CUDA Preview)** kèm truyền tải SSH theo khối khôi phục được, cùng máy chủ stdio MCP thuần Rust trong ứng dụng Desktop (`--cli mcp`, 15 tool gọn nhẹ phủ **96 Live IPC RPC** / 97 phương thức giao thức tính cả `shutdown`; không đi kèm gói Python — xem [`docs/mcp.md`](docs/mcp.md)).

### Tại sao chọn DataForge? (Và khi nào nên dùng công cụ khác)

Các framework lớn từ cộng đồng đã làm rất tốt bài toán huấn luyện quy mô lớn: nếu bạn cần **huấn luyện phân tán nhiều node GPU, Megatron/FSDP hoặc RLHF/GRPO chuyên sâu**, hãy dùng thẳng **[Axolotl](https://github.com/axolotl-ai-cloud/axolotl)**, **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)** hoặc **[TRL](https://github.com/huggingface/trl)**.

**DataForge** giải quyết một khoảng trống thực tế khác ở máy cá nhân: đi trọn vòng đời **tệp thô lộn xộn → tập dữ liệu đã kiểm duyệt → LoRA / steering / chỉnh sửa trọng số từng shard → xuất GGUF/MLX** trên một máy đơn lẻ hoặc Google Colab cá nhân, không phải vật lộn với Docker/Gradio hay hàng loạt script rời rạc.

| Khoảng trống thực tế | Framework lớn (`LLaMA-Factory`, `Axolotl`) | Quy trình Notebook (`Unsloth` / Colab script) | App chạy model (`LM Studio`, `Ollama`) | **DataForge** |
| :--- | :--- | :--- | :--- | :--- |
| **Tệp thô → Dataset đã kiểm duyệt** | Mặc định cần sẵn JSONL / dataset sạch | Tự viết cell parse cho từng bài | Chỉ suy luận (inference) | **Nhập liệu tại chỗ** (`.txt`, `.md`, `.srt`, PDF, SFT), kiểm tra QA, duyệt thủ công & lưu vết SQLite |
| **Kích thước & Cài đặt Desktop** | Cây phụ thuộc PyTorch / CUDA / Gradio nặng | Mở từng tab trình duyệt, dễ trôi trạng thái cell | App nhẹ nhưng không train/curate | **App Tauri bản địa ~20 MB** (sidecar chỉ stdlib); thư viện ML nặng nằm tách biệt ở venv ngoài hoặc Colab |
| **Steering & Sửa trọng số O(1)-RAM** | Tập trung LoRA / SFT / alignment | Hook PyTorch thủ công; dễ tràn RAM khi sửa model | Chỉ chạy model đã quantize | **Steering đối lập trực quan**, abliteration đa tầng & **chỉnh sửa `.safetensors` theo luồng 32 MiB giữ RAM phẳng** |
| **Chuyển đổi Local + Colab** | Chủ yếu chạy server/YAML cố định | Chỉ chạy trên cloud notebook (copy/paste thủ công) | Chỉ chạy cục bộ | **Một workspace duy nhất** chuyển mượt giữa Apple Silicon MPS / CUDA / CPU và **Colab cá nhân** (OAuth hoặc `.ipynb`) |
| **Cho AI Agent tự vận hành** | WebUI hoặc YAML phức tạp dễ bấm nhầm | Khó điều khiển ổn định qua notebook UI | Hướng GUI thủ công | **Kèm sẵn `dforge -c agent-brief`** và CLI `--json` / RPC rõ ràng để AI agent thao tác đáng tin cậy |

---

## Cài đặt

### Ứng dụng Desktop (macOS, Windows & Linux)

Bộ cài từng hệ điều hành được build trực tiếp qua [`.github/workflows/desktop-release.yml`](.github/workflows/desktop-release.yml). Tải bản ổn định mới nhất tại [GitHub Releases (`latest`)](https://github.com/rikkurea-boop/DataForge/releases/latest), dùng liên kết trực tiếp `v1.4.1` bên dưới (khớp `pyproject.toml`), hoặc tự build từ mã nguồn:

| Nền tảng | Kiến trúc | Bộ cài / Tải trực tiếp (`v1.4.1`) | Lưu ý lần chạy đầu |
| :--- | :--- | :--- | :--- |
| **macOS** | Apple Silicon (`arm64`) | [`DataForge_1.4.1_aarch64.dmg`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_aarch64.dmg) | Ký ad-hoc — chuột phải `DataForge.app` → **Open** (hoặc `xattr -cr /Applications/DataForge.app`) |
| **Windows** | `x64` | [`DataForge_1.4.1_x64-setup.exe`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_x64-setup.exe) · [`DataForge_1.4.1_x64_en-US.msi`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_x64_en-US.msi) | Có sẵn WebView2 bootstrapper; nếu SmartScreen cảnh báo bản chưa ký, chọn **More info → Run anyway** |
| **Linux** | `x64` (`amd64`) | [`DataForge_1.4.1_amd64.deb`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_amd64.deb) · [`DataForge_1.4.1_amd64.AppImage`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/DataForge_1.4.1_amd64.AppImage) | `.deb`: `sudo apt install ./DataForge_1.4.1_amd64.deb` · `.AppImage`: `chmod +x` rồi chạy (cần WebKitGTK 4.1) |

Kiểm tra toàn vẹn tệp tải về bằng [`SHA256SUMS.txt`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/SHA256SUMS.txt) và chữ ký [`SHA256SUMS.txt.minisig`](https://github.com/rikkurea-boop/DataForge/releases/download/v1.4.1/SHA256SUMS.txt.minisig) (kèm SLSA build provenance). Lưu ý: các liên kết tải trực tiếp ở trên được đồng bộ theo `pyproject.toml` (`1.4.1`); nếu tag `v1.4.1` chưa hoàn tất xuất bản trên kênh phát hành, hãy dùng [`releases/latest`](https://github.com/rikkurea-boop/DataForge/releases/latest) và đối chiếu tên tệp cùng mã kiểm tra trên trang Release đã phát hành. Máy macOS Intel (`x86_64`) và Linux `arm64` có thể tự build từ mã nguồn theo hướng dẫn bên dưới.

### CLI & Gói Python (`dataforge-workbench`)

Yêu cầu **Python 3.11+** (chạy trực tiếp trên **macOS**, **Linux** và **Windows**):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install dataforge-workbench
dforge impact --help
```

Nếu bạn muốn cài mã nguồn hiện tại, thay lệnh cài gói bằng `python -m pip install .` từ thư mục gốc của repo.

Gói mở rộng tùy chọn (chỉ cài khi cần):

Với gói đọc tài liệu, hãy chạy lệnh từ thư mục gốc của repo. Bản Pillow đã ghim có bản sửa CVE-2026-137940 và cần trình biên dịch C cùng bộ phát triển JPEG và zlib. Cài trực tiếp từ PyPI hoặc dùng môi trường cũ sẽ không tự nhận bản sửa này.

```bash
python -m pip install -r requirements-pillow.txt "dataforge-workbench[docling]"        # Đọc PDF/DOCX/PPTX
python -m pip install -r requirements-pillow.txt "dataforge-workbench[unstructured]"   # Bộ đọc tài liệu dự phòng
python -m pip install "dataforge-workbench[asr]"            # Bóc băng Whisper cục bộ
python -m pip install "dataforge-workbench[nllb]"           # Dịch NLLB cục bộ
```

Để chạy huấn luyện trên GPU/MPS cục bộ trong `DataForge.app`, trỏ **Local Python Path** tới môi trường Python đã cài PyTorch, Transformers, PEFT, TRL và Safetensors.

---

## Bắt đầu nhanh

Hai luồng khởi đầu dưới đây **độc lập với nhau** — tệp ghi chú thô không thể đưa thẳng vào bước fine-tune SFT. Các tệp mẫu (`sample_notes.txt`, `sample_sft.jsonl`, `sample_sft_vi.jsonl`, `sample_steering_pairs.jsonl`) nằm trong [`examples/`](examples/README.md) (gói PyPI không kèm `examples/`; hãy lưu tệp về máy nếu chỉ cài qua PyPI).

### Luồng A: Chuẩn bị & xuất tệp ghi chú thô (`sample_notes.txt`)

Chạy từ thư mục gốc repo (hoặc lưu [sample_notes.txt](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/examples/sample_notes.txt) vào `./examples/sample_notes.txt`):

```bash
dataforge init --workspace ./my-workspace
dataforge run --workspace ./my-workspace --source ./examples/sample_notes.txt --profile text
dataforge status --workspace ./my-workspace
dataforge export --workspace ./my-workspace --run RUN_ID --output ./verified-dataset
```

**Kết quả mong đợi:** `counts.accepted = 1`, `exports.train.record_count = 1`, `validation = 0`, `test = 0`.

> **Lưu ý (`DF812 INSTRUCTION_TARGET_MISSING`):** Ghi chú văn bản thuần không có cặp câu hỏi/đáp án. Nếu lấy `manifest_artifact_id` của Luồng A đưa vào `dataforge studio finetune`, lệnh sẽ báo lỗi `DF812 INSTRUCTION_TARGET_MISSING`. Để tạo notebook huấn luyện SFT, hãy nhập dữ liệu có cặp lệnh–đáp án ở **Luồng B** bên dưới.

### Luồng B: Nhập bộ cặp SFT & xuất notebook huấn luyện (`sample_sft_vi.jsonl`)

Dùng tệp SFT `.jsonl`, `.csv` hoặc `.tsv` có cả đầu vào và đáp án mẫu (ví dụ [sample_sft_vi.jsonl](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/examples/sample_sft_vi.jsonl), gồm 6 mẫu phân loại yêu cầu hỗ trợ tiếng Việt):

- **Ứng dụng Desktop:** Vào **Dữ liệu → Nhập nhanh...** và chọn `examples/sample_sft_vi.jsonl`.
- **CLI của bản Desktop:** `dforge studio pairs-import ./examples/sample_sft_vi.jsonl --workspace ./my-workspace` (chỉ có trên binary Rust của Desktop, không có trong gói Python).
- **API Python (dùng được khi chỉ cài qua PyPI):**

```bash
python -c "import json; from dataforge_workbench.studio.pairs import import_sft_pairs_file; print(json.dumps(import_sft_pairs_file('./my-workspace', './examples/sample_sft_vi.jsonl', task_type='classification'), ensure_ascii=False, indent=2))"
```

**Kết quả mong đợi với `sample_sft_vi.jsonl`:** `accepted_count = 6`, `task_type = "classification"`, `label_counts = {"ky_thuat": 2, "tai_khoan": 2, "thanh_toan": 2}`, `split_counts = {"train": 6, "validation": 0, "test": 0}`, `eval_count = 0`. Do có dưới 20 mẫu, toàn bộ 6 dòng được đưa vào `train` và `qa_warnings` có cảnh báo `NO_EVAL_SPLIT` (chưa có tập kiểm tra) cùng `CLASSIFICATION_LABEL_DISTRIBUTION` và `SMALL_DATASET` phù hợp với phân loại (không còn cảnh báo lệch độ dài hay khuyên thêm dữ liệu dịch thuật).

Dùng `manifest_artifact_id` trả về từ **Luồng B** để xuất notebook `.ipynb` cho Colab (hoặc bỏ `--execution-mode notebook_fallback` sau khi cấu hình OAuth Colab):

```bash
# Tùy chọn: đăng nhập Google OAuth Desktop bằng tài khoản của bạn cho Colab
dataforge studio colab-login --workspace ./my-workspace --client-id-file ./client_secret.json

# Chạy fine-tune bằng mã manifest SFT từ Luồng B (KHÔNG dùng mã của Luồng A)
dataforge studio finetune \
  --workspace ./my-workspace \
  --base-model unsloth/Qwen3-0.6B-unsloth-bnb-4bit \
  --manifest SFT_MANIFEST_ARTIFACT_ID \
  --execution-mode notebook_fallback

# Thêm cặp đối lập và trích xuất steering vector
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

> Chế độ chạy cục bộ MPS/CUDA/CPU, chỉnh sửa trọng số từng shard, kiểm tra trọng số/vector, đánh giá hàng loạt và xuất mô hình được tích hợp trong `DataForge.app` và API Python `StudioService`.

### Chạy mô hình đã xuất

```bash
# Ollama (định dạng GGUF)
ollama create my-model -f ./studio/exports/my-model.Modelfile
ollama run my-model
```

Thư mục `hf_merged` đã xuất có thể dùng trực tiếp với `mlx_lm` hoặc chuyển đổi bằng `ct2-transformers-converter`.

---

## Build từ mã nguồn

Yêu cầu Node.js, Rust và Python 3.12.14 trên hệ điều hành đích (**macOS**, **Windows** hoặc **Linux**, xem [`docs/DESKTOP_RELEASE.md`](docs/DESKTOP_RELEASE.md)):

```bash
cd apps/desktop
npm ci
python3 scripts/bootstrap_sidecar_build_env.py   # Windows: python scripts\bootstrap_sidecar_build_env.py
npm run build:release
```

---

## Bảo mật & Quyền riêng tư

- **Thông tin xác thực ở lại máy bạn:** Khóa OAuth và token chỉ lưu trong `<workspace>/.secrets/` (`0600`), tự động ẩn khỏi log và chẩn đoán.
- **Kết nối thẳng tài khoản Colab cá nhân:** Không qua máy chủ trung gian; tự động tắt GPU VM sau khi hoàn tất.
- **Tách biệt môi trường chạy:** Ứng dụng Desktop chỉ đóng gói thư viện chuẩn Python; gỡ ứng dụng không ảnh hưởng đến workspace và mô hình đã xuất.
- **Gia cố an toàn runner & preset (fail-closed):** Script huấn luyện tự sinh bắt buộc `use_safetensors=True` và `trust_remote_code=False`, chặn checkpoint VLM chỉ có `.bin` hoặc checkpoint MLX đã quantize trước khi nạp, kiểm tra nghiêm ngặt preset JSON bất biến (giới hạn độ sâu, kiểu số/boolean, ký tự surrogate) và vượt qua kiểm định thuần stdlib cả tĩnh lẫn động.

---

## Tài liệu & Giấy phép

- [Bộ dữ liệu mẫu chạy thử (`examples/`)](examples/README.md) — Tệp văn bản, SFT JSONL và cặp steering mẫu
- [Hướng dẫn máy chủ MCP (`docs/mcp.md`)](docs/mcp.md) — Kết nối Claude Desktop, Cursor, Antigravity, VS Code hoặc Codex qua binary Rust của Desktop (`--cli mcp`, không có trong gói Python)
- [Chính sách ổn định & Khóa hợp đồng SemVer (`docs/STABILITY.md`)](docs/STABILITY.md)
- [Ma trận hỗ trợ phần cứng & hệ điều hành (`docs/SUPPORT_MATRIX.md`)](docs/SUPPORT_MATRIX.md)
- [Hướng dẫn build & phát hành Desktop đa nền tảng](docs/DESKTOP_RELEASE.md)
- [Lộ trình công khai (`ROADMAP.md`)](docs/ROADMAP.md) · [Thảo luận cộng đồng (`Discussions`)](https://github.com/rikkurea-boop/DataForge/discussions)
- [Nhật ký thay đổi (`CHANGELOG.md`)](CHANGELOG.md) · [Đóng góp (`CONTRIBUTING.md`)](CONTRIBUTING.md) · [Quy tắc ứng xử (`CODE_OF_CONDUCT.md`)](CODE_OF_CONDUCT.md) · [Chính sách bảo mật (`SECURITY.md`)](SECURITY.md)
- Phát hành theo giấy phép [Apache License 2.0](LICENSE)
