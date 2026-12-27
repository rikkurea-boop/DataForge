# Kiểm Toán Lỗi Hệ Thống Training, Colab Runner & Desktop App (`v1.3.0`)

Tổng hợp toàn bộ **9 lỗi thực tế** đã phát hiện và ghi nhận trong các phiên chạy huấn luyện, benchmark Wave 4, Tinh chỉnh M3 Eval Lab, Trụ cột A đa nhiệm và đóng gói macOS desktop (`v1.3.0`), kèm nguyên nhân gốc rễ, vị trí tệp trong mã nguồn, phương án vá triệt để và bài kiểm thử xác minh.

---

## P0 — Lỗi Nghiêm Trọng (Rò rỉ GPU, Treo tiến trình, Crash môi trường)

### 1. Rò rỉ Google Colab GPU Runtime sau một lần gọi `delete_runtime()`
- **Hiện tượng quan sát:** Khi tiến trình kết thúc hoặc hủy (như `task-646`, `task-676`, `task-841`), lệnh xóa runtime đơn lẻ đôi khi trả về thành công nhưng `list_runtimes()` vẫn còn `1` runtime GPU A100 đang chạy và tiếp tục tính cước.
- **Vị trí liên quan:**
  - `src/dataforge_workbench/studio/service.py` (`_release_colab_runtime`)
  - `src/dataforge_workbench/studio/colab.py` (`delete_runtime`, `_colab_backend.release_runtime`)
- **Nguyên nhân gốc rễ:** Colab API trả trạng thái bất đồng bộ hoặc bỏ qua một request `delete_runtime` khi VM đang chuyển trạng thái/đồng bộ quota; `release_runtime` chưa xác minh lại bằng `list_runtimes()` sau khi xóa.
- **Phương án vá:**
  1. Thực hiện xóa 2 lượt (`delete_runtime` → đợi 2 giây → `list_runtimes()` kiểm tra còn tên runtime đó không → xóa lần 2 nếu vẫn tồn tại), áp dụng chuẩn cho cả đường thành công lẫn ngoại lệ trong khối `finally`.
  2. Bổ sung API và huy hiệu (badge) "Colab GPU đang bật" + nút **Tắt cưỡng bức tất cả runtime** trên thanh trên cùng của Model Studio để người dùng tự kiểm tra tức thì.
- **Kiểm thử xác minh:** Unit test mock `list_runtimes()` trả về `[{"name": rt}]` ở lần kiểm tra đầu tiên sau `delete_runtime()`, xác nhận `release_runtime` tự động gọi xóa lại lần 2 và chỉ trả `True` khi `list_runtimes()` sạch bóng `rt`.

### 2. Đứt kết nối WebSocket Jupyter & Idle VM Reap giữa chừng khi train dài
- **Hiện tượng quan sát:** Phiên Wave 4 (`task-558`, `task-646`) bị ngắt kết nối `Jupyter WebSocket closed unexpectedly` hoặc gặp `HTTP 404` trên `pipeline.log` ở phút thứ ~24 trên L4 khi Colab tưởng kernel nhàn rỗi và thu hồi VM.
- **Vị trí liên quan:**
  - `src/dataforge_workbench/studio/colab.py` (`execute_code_on_jupyter`)
  - `src/dataforge_workbench/studio/service.py` (luồng thực thi `finetune_launch` trên Colab)
- **Nguyên nhân gốc rễ:** Giữ một WebSocket Jupyter mở liên tục suốt hàng chục phút dễ bị proxy Colab cắt; đồng thời nếu tiến trình train chạy nền mà kernel Jupyter không có hoạt động định kỳ, bộ đếm nhàn rỗi của Colab sẽ thu hồi VM.
- **Phương án vá:**
  1. Chuyển toàn bộ runner Colab trong `studio/service.py` sang mô hình **detached background worker** (`start_new_session=True`), tách hẳn khỏi WebSocket đơn lẻ.
  2. Theo dõi tiến độ bằng HTTPS polling đọc `pipeline.log` và `pipeline.rc`, kèm **kernel heartbeat mỗi 8 phút** và **làm mới OAuth token + `connectionInfo` mỗi 10 phút**.
- **Kiểm thử xác minh:** Integration test mô phỏng mất kết nối poll `StudioError` tạm thời và kiểm tra cơ chế tự làm mới `connectionInfo` trước khi tiếp tục poll.

### 3. Đổ vỡ môi trường Colab Python 3.13 + CUDA 13.0 (`TF/ml_dtypes`, `bitsandbytes`, `tyro`)
- **Hiện tượng quan sát:**
  - `task-520` / `task-582`: `SystemError` trong `ml_dtypes._ml_dtypes_ext` khi `transformers` tự động import TensorFlow biên dịch cho NumPy 2.x trên Colab sau khi cài `numpy==1.26.4`.
  - `task-601`: `Configured CUDA binary not found: libbitsandbytes_cuda130.so` với `bitsandbytes==0.46.1`.
  - `task-621`: `AttributeError: __class_getitem__` trong `tyro==0.8.14` trên Python 3.13.
- **Vị trí liên quan:**
  - `src/dataforge_workbench/studio/finetune_templates.py`
  - `src/dataforge_workbench/studio/steering.py` (`_steering_required_packages`)
  - `src/dataforge_workbench/studio/finetune_export.py`
- **Nguyên nhân gốc rễ:** Các script được sinh từ `studio/` chưa khóa phiên bản `bitsandbytes>=0.51.0` (hỗ trợ CUDA 13.0), `tyro>=0.9.35` (tương thích Python 3.13), và chưa chèn các biến môi trường tắt hoàn toàn TensorFlow/Flax/JAX trước mọi lệnh import.
- **Phương án vá:**
  1. Bơm cố định `USE_TF=0`, `USE_FLAX=0`, `USE_JAX=0`, `USE_TORCH=1`, `TRANSFORMERS_NO_TF=1`, `TRANSFORMERS_NO_FLAX=1` vào đầu mọi worker/notebook template do Studio sinh ra.
  2. Ghim tối thiểu `bitsandbytes>=0.51.0` và `tyro>=0.9.35` khi dựng lệnh `pip install` cho Colab CUDA 13 + Python 3.13.
  3. Bắt buộc chạy bước **import smoke check** (`import transformers, peft, trl, bitsandbytes`) ngay sau khi cài gói và ghi rõ traceback vào `pipeline.log` nếu lỗi.
- **Kiểm thử xác minh:** Unit test kiểm tra nội dung script/notebook được sinh bởi `finetune_templates.py` và `steering.py` luôn chứa đầy đủ biến môi trường `USE_TF="0"`, `TRANSFORMERS_NO_TF="1"` và phiên bản gói hợp lệ.

---

## P1 — Lỗi Trạng Thái, Phiên Bản & Giao Diện Điều Khiển

### 4. "Lượt chạy ma" (`ghost run`) treo mãi trạng thái `running_training` và nhãn cứng `"Đang cài Unsloth & huấn luyện..."`
- **Hiện tượng quan sát:** Trên ảnh chụp màn hình Model Studio, lượt chạy cũ đã hủy `ft-pillara-5b0592cee291` vẫn hiển thị thanh tiến độ xanh dương đang chạy với nhãn `"Đang cài Unsloth & huấn luyện..."`, dù thực tế `task-841` đã dừng từ lâu và `Active runtimes: 0` (cũng không hề dùng Unsloth).
- **Vị trí liên quan:**
  - `src/dataforge_workbench/studio/service.py` (`cancel_run`, cơ chế nạp danh sách run ở `overview` / `runs_list`)
  - `apps/desktop/src/` (thành phần hiển thị `ModelStudioRoute` / `Lịch sử chạy`)
- **Nguyên nhân gốc rễ:**
  1. Khi tiến trình ngoài CLI hoặc app bị tắt/hủy cưỡng bức mà không đi qua `svc.cancel_run()`, file `<run_id>.json` trên đĩa vẫn giữ `status: "running_training"`. Desktop UI không đối chiếu trạng thái run với `_ACTIVE_RUN_HANDLES` hoặc `list_runtimes()`.
  2. Chuỗi hiển thị tiến độ của frontend đang gắn nhãn chung `"Đang cài Unsloth & huấn luyện..."` cho trạng thái `running_training` bất kể runner dùng Unsloth hay Transformers/PEFT/Surgery.
- **Phương án vá:**
  1. Khi Desktop/Sidecar khởi động hoặc tải danh sách runs, tự động đối chiếu các bản ghi có trạng thái không phải terminal (`allocating_gpu`, `uploading_dataset`, `running_training`, `downloading_adapter`): nếu không có handle sống trong `_ACTIVE_RUN_HANDLES`, `updated_at` quá 120 giây không cập nhật và không có Colab runtime tương ứng đang bật, chuyển trạng thái sang `"interrupted"` với `gpu_auto_shutdown: true`.
  2. Đồng bộ hóa việc cập nhật `<run_id>.json` trong khối `finally` của mọi CLI benchmark runner khi nhận `SIGINT`/`SIGTERM`/hủy tác vụ.
  3. Cập nhật UI frontend đọc `stage` / `config_summary` thực tế thay vì ghi cứng tên `"Unsloth"`.
- **Kiểm thử xác minh:** Unit test tạo một file run `.json` mồ côi `status="running_training"` có `updated_at` quá hạn, gọi `service.list_runs()` / `overview()` và xác nhận trạng thái tự động chuyển về `"interrupted"`.

### 5. Sai lệch phiên bản hiển thị `DataForge 1.2.0` ở thanh đáy desktop app (`adapter.py`)
- **Hiện tượng quan sát:** Sau khi nâng cấp `pyproject.toml`, `package.json`, `tauri.conf.json` và `Cargo.toml` lên `1.3.0`, góc phải dưới của `DataForge.app` vẫn hiển thị `DataForge 1.2.0`.
- **Vị trí liên quan:**
  - `src/dataforge_workbench/desktop/adapter.py` (dòng 34: `DATAFORGE_VERSION`)
- **Nguyên nhân gốc rễ:** Giá trị `DATAFORGE_VERSION` được gán cứng thành `"1.2.0"` trong mã Python của sidecar tách biệt với 4 tệp cấu hình còn lại.
- **Phương án vá:**
  - **Đã vá nóng (Hotfix):** Đã cập nhật `DATAFORGE_VERSION = "1.3.0"` trong `adapter.py` và build cài lại `/Applications/DataForge.app`.
  - **Vá triệt để:** Đọc phiên bản động từ `importlib.metadata.version("dataforge-workbench")` (fallback đọc `pyproject.toml`), đồng thời thêm unit test tự động trong CI kiểm tra sự trùng khớp phiên bản trên cả 5 nơi (`pyproject.toml`, `adapter.py`, `package.json`, `tauri.conf.json`, `Cargo.toml`).
- **Kiểm thử xác minh:** `pytest` khẳng định phiên bản trong `adapter.py` (hoặc metadata runtime) khớp 100% với `tauri.conf.json` và `pyproject.toml`.

### 6. Lỗi đường dẫn kép `/content/content/` và treo im lặng 40 phút khi launcher Colab lỗi sớm
- **Hiện tượng quan sát:** Ở `task-841`, `run_pillar_a_multitask_benchmark.py` nối chuỗi `/content/` với kết quả `to_jupyter_contents_path(".", in_colab=True)` (vốn đã chứa `content/.`), gây lỗi `[Errno 2] No such file or directory: '/content/content/./pillar_a_pipeline.py'`. Do `pipeline.py` không chạy, `pipeline.rc` không bao giờ được tạo và vòng poll đợi tới khi hết ngưỡng 2400s.
- **Vị trí liên quan:**
  - `src/dataforge_workbench/studio/telemetry.py` (`to_jupyter_contents_path`)
  - Mọi launcher Colab trong `studio/` và `benchmarks/`
- **Nguyên nhân gốc rễ:** Hàm nhận một đường dẫn cục bộ tương đối và trả về đường dẫn có tiền tố `content/` khiến bên gọi dễ ghép nhầm thêm `/content/`; đồng thời vòng polling chỉ trông chờ `pipeline.rc` mà không kiểm tra PID hoặc báo lỗi sớm nếu `pipeline.log` chứa thông báo crash khởi động.
- **Phương án vá:**
  1. Trong `launcher_code`, luôn chuẩn hóa gốc tệp từ `src_root = "/content" if in_colab else "."`, kiểm tra `src.is_file()` trước khi `Popen`, và throw lỗi đồng bộ ngay tại `execute_code_on_jupyter`.
  2. Ghi tệp `pipeline.pid` và kiểm tra trạng thái sống (`os.kill(pid, 0)`) trong vòng polling mỗi 30 giây: nếu PID đã chết mà không có `pipeline.rc`, dừng ngay trong 10 giây thay vì chờ hết timeout.
- **Kiểm thử xác minh:** Test chạy `--dry-run` và kiểm tra tĩnh AST/ruff đối với `launcher_code` + unit test mô phỏng PID chết sớm không có `pipeline.rc`.

---

## P2 — Cải Thiện Thuật Toán Trọng Số & Đóng Gói Phát Hành

### 7. Áp dụng `Iso-C` làm phẳng phổ cứng cho bài toán đơn tác vụ làm giảm điểm SFT
- **Hiện tượng quan sát:** Ở Wave 4 đơn nhiệm JA→VI, `M3_DataForge_IsoC_Surgery` (`BLEU 11.717`, `PPL 301.63`) tụt sâu hơn `M2_DataForge_SFT` (`BLEU 12.780`, `PPL 196.50`), và kể cả sau 500 bước polish (`M3_v2`, `BLEU 12.671`, `PPL 234.68`) vẫn chưa vượt `M2`. Ngược lại, ở Trụ cột A đa nhiệm xung đột (JA→VI + Text-to-SQL), `M3_DataForge_TSV_Surgery` đạt **101.18% Joint Gain Retention** và thắng LLaMA-Factory có ý nghĩa thống kê (`p = 0.0033`).
- **Vị trí liên quan:**
  - `src/dataforge_workbench/cli/cmd_surgery.py`
  - Giao diện Eval Lab Surgery trong `apps/desktop/src/`
- **Nguyên nhân gốc rễ:** Làm phẳng toàn bộ giá trị kỳ dị (`Iso-C`) hữu ích khi cân bằng nhiều tác vụ có độ lớn gradient chênh lệch mạnh, nhưng trên **một tác vụ đơn lẻ đã hội tụ tốt**, việc ép phẳng sẽ triệt tiêu các thành phần kỳ dị chủ đạo mang năng lực dịch.
- **Phương án vá:**
  1. Thêm bộ cảnh báo pre-flight trong CLI và Eval Lab: tự động khuyến nghị **`TSV-M` (`tsv_merge_lora_layer`)** + **Eval Lab Calib Pareto Sweep** làm mặc định cho gộp đa nhiệm, và cảnh báo nếu người dùng áp `Iso-C` cứng lên các adapter trùng tác vụ.
  2. Bắt buộc hiển thị cột so sánh `Anchor ΔPPL` và `Pareto Sweep` khi chạy phẫu thuật phổ.
- **Kiểm thử xác minh:** Test tích hợp thuật toán `tsv_merge_lora_layer` vs `ties_merge_matrices` và unit test cảnh báo pre-flight cho trùng tác vụ.

### 8. Hệ số `alpha` bị nhân bình phương (`alpha²`) trong `lora_surgery.py`
- **Hiện tượng quan sát:** Khi thử nghiệm đối chiếu PyTorch với `tsv_merge_lora_layer` / `iso_c_merge_lora_layer` ở giá trị `alpha != 1.0`, hàm `_tasks()` nhân `B` với `scale * alpha` và `_render()` lại nhân tiếp với `alpha` một lần nữa.
- **Vị trí liên quan:**
  - `src/dataforge_workbench/studio/lora_surgery.py` (`_tasks` dòng 135–150, `_render` dòng 151–160)
- **Nguyên nhân gốc rễ:** Hai helper cùng nhân `alpha` khiến kết quả bị phóng đại/thu nhỏ theo `alpha²` (chỉ vô tình đúng khi `alpha == 1.0`).
- **Phương án vá:** Chỉ áp dụng hệ số `alpha` tổng một lần duy nhất ở `_render()` (hoặc chỉ một nơi ở `_tasks()`), giữ `_render()` thuần cộng có trọng số; kiểm tra tương thích với toàn bộ test hiện hành.
- **Kiểm thử xác minh:** Unit test xác nhận `tsv_merge_lora_layer(..., alpha=2.0) == 2.0 * tsv_merge_lora_layer(..., alpha=1.0)` trong sai số dấu phẩy động `< 1e-6`.

### 9. Bộ quét rò rỉ đường dẫn cục bộ trên binary Rust `dataforge-desktop` khi chạy `build:release`
- **Hiện tượng quan sát:** Ở cuối `task-763` và `task-891`, `build_release.py` đóng gói và ad-hoc sign thành công `DataForge.app` & `.dmg`, nhưng bước quét cuối báo thoát lỗi `1` vì còn sót chuỗi khớp `:home` / `:repository` bên trong nhị phân `Contents/MacOS/dataforge-desktop` dù đã đặt `CARGO_ENCODED_RUSTFLAGS` remap path.
- **Vị trí liên quan:**
  - `apps/desktop/scripts/build_release.py` (`_encoded_rustflags`, `_scan_paths`)
  - `apps/desktop/src-tauri/` (`Cargo.toml`, `build.rs`)
- **Nguyên nhân gốc rễ:** Một số crate phụ thuộc hoặc macro Rust (`env!("CARGO_MANIFEST_DIR")`, đường dẫn bên trong resource/panic string hoặc crate không đi qua `--remap-path-prefix` trong chế độ release chuẩn) vẫn ghi chuỗi gốc vào section `.rodata` của binary, và `build_release.py` chặn thoát 1 khi kiểm tra bản phát hành công khai.
- **Phương án vá:**
  1. Kiểm tra chuỗi chính xác đang còn trong `dataforge-desktop` bằng công cụ phân tích symbol/strings để xác định crate/macro sinh đường dẫn và xử lý triệt để trước khi phát hành bản công khai (GitHub Release).
  2. Bổ sung cờ `--local-install` (hoặc tương đương) cho quy trình build cài máy cục bộ, đồng thời giữ chế độ `strict` mặc định (fail-closed) cho bản phát hành công khai.
- **Kiểm thử xác minh:** Chạy `build_release.py` không có bất kỳ phát hiện `:home` / `:repository` nào trước khi đánh tag phát hành công khai.

### 10. Trải nghiệm Phẫu thuật Trọng số phân mảnh, nặng kỹ thuật và khó biết bắt đầu từ đâu (`ViewTuning` Redesign)
- **Hiện tượng quan sát:** Khi mở phần kiểm tra/chỉnh sửa trọng số (`WeightVectorInspector.tsx` trong Eval Lab), người dùng bị choáng bởi biểu mẫu kỹ thuật rời rạc (`SurgeryWorkbench` nằm thu gọn trong `<details>` với thông báo `"Chỉ tạo JSON cho API Python. Ứng dụng không áp dụng các tùy chọn này."`, phải tự nhập `Layer`, `CSV Protected Heads`, `Total heads`, `SAE Multi-Vector JSON`, `Vector ID`...), thiếu hoàn toàn quy trình 3 bước trực quan như phong cách EasyTuning của LLaMA-Factory.
- **Vị trí liên quan:**
  - `apps/desktop/src/WeightVectorInspector.tsx` (`SurgeryWorkbench`, `WeightInspectorSection`)
  - `apps/desktop/src/studio/EvalLabPage.tsx` (cách tổ chức tab/luồng điều hướng Eval Lab)
  - `apps/desktop/src/i18n.tsx`, `apps/desktop/src/styles.css`
- **Nguyên nhân gốc rễ:** Chức năng phẫu thuật trọng số được ghép dần theo từng API rời (`weights_edit`, `weights_stream_bake`, `extract_steering_vector`, `merge_lora`) mà chưa có lớp điều phối UX **"ViewTuning" 3 bước**: (1) Chọn mục tiêu thực tế + Nguồn model/adapter → (2) Tinh chỉnh nhẹ bằng thanh trượt/preset + Preview trực quan (`Super-Weight Guard`, chỉ số an toàn, ước tính `ΔPPL`) → (3) Bấm **Chạy Phẫu thuật Trực tiếp** qua `desktopIpc.studioWeightsStreamBake` / `studioWeightsEdit` (kèm tùy chọn nâng cao thu gọn cho chuyên gia).
- **Phương án vá:**
  1. Thiết kế lại phần đầu `WeightInspectorSection` / `SurgeryWorkbench` theo mô hình **ViewTuning (Phẫu thuật Trọng số Trực quan 3 bước)** ngay trong app:
     - **Bước 1 — Chọn Mục tiêu & Nguồn:** Chọn 1 trong 3 thẻ mục tiêu dễ hiểu (*Khử nhiễu & Làm sạch Adapter*, *Điều hướng Hành vi Không cần Retrain*, *Giữ An toàn Lượng tử hóa*), tự động điền preset module (`down_proj`, `o_proj`), bảo vệ Super-Weight bật mặc định.
     - **Bước 2 — Ngắm & Chỉnh Trực quan (`ViewTuning`):** Thanh trượt cường độ (`alpha`), chế độ bảo toàn chuẩn hàng (`preserveNorm`), tự động chọn từ danh sách `vectors` có sẵn thay vì gõ tay `vector_id`, và **Bảng So Sánh/Dự báo Rủi ro** rõ ràng trước khi bấm chạy.
     - **Bước 3 — Thực thi 1-Chạm & So sánh Trước/Sau:** Gọi trực tiếp `studioWeightsStreamBake` / `studioWeightsEdit` ngay trong app (không còn chỉ là ô copy JSON), giữ phần cấu hình chuyên sâu (`Head Surgery`, `SAE JSON`, `API JSON Preview`) trong ngăn *Tùy chọn Nâng cao* thu gọn.
  2. Giữ tương thích ngược toàn bộ `aria-label`, `data-testid` và regression tests hiện có của `WeightVectorInspector`.
- **Kiểm thử xác minh:** Vitest (`WeightVectorInspector.test.tsx`, `StudioPages.test.tsx`, `SecurityHardener3.test.tsx`, `Team2BRegressions.test.tsx`, `FrontendRound4Regressions.test.tsx`) toàn bộ pass, xác minh người dùng chọn preset → điều chỉnh thanh trượt → thực thi trực tiếp qua IPC thành công.
