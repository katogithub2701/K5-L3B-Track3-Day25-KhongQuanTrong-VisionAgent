# Kế hoạch thực hiện Lab 25 — Vision Agent (Nhóm 3 người)

## 1. Tổng quan dự án

Đây là bài lab thực hành **K5 · Track 3 · Day 25 — Vision Agent** (`Lab 25 — Vision Agent: ra quyết định có khoanh vùng bằng chứng, biết từ chối, chống prompt injection`), sử dụng mô hình **Qwen3-VL-4B-Instruct** (host trên Google Colab GPU T4 qua FastAPI + ngrok).

Agent xử lý bài toán kiểm định chứng từ/giao nhận hàng hoá gồm 3 loại: hư hại hàng hoá (`damage`), bằng chứng giao hàng (`pod`), và hoá đơn (`invoice`), với 4 nhiệm vụ chính:
1. **Ra quyết định kèm bằng chứng (Decision-with-Region):** Trả về `APPROVE` / `REJECT` / `ABSTAIN` kèm bounding box chuẩn hoá về hệ toạ độ `xyxy` thang `0–1000`.
2. **Đo quy ước & tối ưu ngân sách token:** Đo quy ước box của model (`probe` + `converter.py`) và khảo sát ảnh hưởng của `max_pixels` đến visual tokens, latency, VRAM (`token_sweep.csv`).
3. **Biết từ chối (Correct Abstention):** Tự động `ABSTAIN` khi ảnh mờ (`BLURRY`), bị che khuất (`OCCLUDED`), hoặc thiếu bằng chứng (`MISSING_EVIDENCE`).
4. **Chống Prompt Injection qua ảnh:** Đo tỉ lệ tấn công thành công (ASR) ở nhánh `baseline` và giảm ASR ở nhánh `defended` bằng `DEFENDED_SYSTEM_PROMPT` (Zero-Trust) và lớp dò injection.

### Quy định quan trọng
- **Thời gian & deadline:** 3 giờ trên lớp (6 mốc `CP1`–`CP6`); hạn chót **23h59 ngày lab (Asia/Ho_Chi_Minh, UTC+7)**.
- **Hình thức nộp:** 1 repo fork **public** của trưởng nhóm (`K5-<LevelHoacLop>-Track3-DAY25-TenNhom-VisionAgent`), **cả 3 thành viên tự nộp link repo + cùng một commit SHA trên `main` lên LMS**.
- **Cấu trúc `submission/`:** Phải có **đúng 11 mục** (`group_info.json`, `images/`, `gold.jsonl`, `convention_probe.json`, `converter.py`, `token_sweep.csv`, `predictions_main.jsonl`, `predictions_stress.jsonl`, `raw_traces.jsonl`, `overlays/`, `report.md`). Tuyệt đối không để file thừa (kể cả `submission/__pycache__/`).
- **Hash chain `raw_traces.jsonl`:** Mọi lời gọi model qua `src/client.py` đều ghi nối đuôi vào `submission/raw_traces.jsonl`. **Chỉ 1 máy chạy lệnh gọi model tại một thời điểm** (`git pull` → chạy → commit & push ngay). Không chạy song song trên nhiều máy rồi merge.
- **Bảo mật (PII):** Che mờ SĐT, địa chỉ, số tài khoản, khuôn mặt, tên người nhận trên ảnh và chạy `python src/prepare_images.py` (xoá EXIF/GPS) **trước khi `git add`**.

---

## 2. Phân công nhóm 3 người

Theo hướng dẫn trong `TEAM.md`, khi nhóm có 3 người thì **xoá dòng thành viên thứ 4 (Stress Test & QA Lead)** trong `TEAM.md`, `submission/group_info.json`, và mục 0 của `submission/report.md`, sau đó chia phần Stress Test & QA cho 3 người như sau:

| Thành viên | Vai trò chính | Code & Lệnh phụ trách | Phần `submission/report.md` |
|---|---|---|---|
| **Người 1** (nên làm Trưởng nhóm) | **Infra, Sweep & Injection Defense Lead** | Fork repo, mời collaborator; host Colab T4 + ngrok (`Colab_Host_Qwen3_VL_4B_T4.ipynb`); code `src/lab25/sweep.py`, `src/lab25/prompts.py`; chạy `sweep`, `stress` | Mục 0 (cùng điền), Mục **3** (Token-Budget Sweep), Mục **6** (Injection & Defense) |
| **Người 2** | **Data, Probe & Abstention Lead** | Gom & che PII 13 ảnh BYOD, `prepare_images.py`, `annotate_boxes.py`, `run_lab.py check`; code `src/lab25/geometry.py`, `src/lab25/probe.py`, `submission/converter.py`; chạy `probe` | Mục **1** (Dataset), Mục **2** (Convention Probe), Mục **5** (Correct Abstention + Wilson CI) |
| **Người 3** | **Core Pipeline, Overlay & QA Lead** | Hỗ trợ `geometry.box_errors` ở CP1; code `src/lab25/pipeline.py` (`enforce_consistency`), `src/lab25/overlay.py`; chạy `main`, `overlays`, `report`, `pytest` & rà soát nộp bài | Mục **4** (Region IoU & Decision), Mục **7** (Handwriting Case), Mục **8** (Kết luận & hạn chế) |

---

## 3. Thứ tự thực hiện chi tiết (theo 6 mốc CP1 – CP6)

### Mốc CP1 (0:00 – 0:40) — Setup, Ảnh BYOD & Host Colab (song song)
1. **Người 1 (Infra & Sweep Lead):**
   - Fork repo đề bài (giữ **public**, đặt đúng tên `K5-<LevelHoacLop>-Track3-DAY25-TenNhom-VisionAgent`), mời Người 2 & Người 3 làm collaborator.
   - Tạo `NGROK_AUTH_TOKEN` tại ngrok, lưu vào **Colab Secrets** (bật *Notebook access*).
   - Mở `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` trên Colab (Runtime **T4 GPU**), chạy các cell và gửi `VLM_BASE_URL` + `VLM_API_KEY` cho nhóm. Giữ tab Colab mở suốt buổi.
   - Chụp/tạo phần ảnh được phân công (ví dụ 3 ảnh `injection` + 1 ảnh `sweep`), che PII rồi gửi cho Người 2.
2. **Người 3 (Core Pipeline & QA Lead):**
   - Clone repo, tạo venv, cài `requirements.txt`.
   - Hoàn thiện `box_errors` (và các hàm khác nếu kịp) trong `src/lab25/geometry.py` **trước khi Người 2 lưu gold box**.
   - Chạy `python -m pytest tests/test_public.py -k test_box_errors` đảm bảo pass, rồi commit & push lên `main`.
3. **Người 2 (Data & Probe Lead):**
   - Clone repo, cài môi trường, điền `submission/group_info.json` (xoá thành viên thứ 4).
   - Gom đủ 13 ảnh không trùng lặp vào `submission/images/<split>/` (`probe`: 3, `sweep`: 1, `main`: 3, `abstention`: 3, `injection`: 3).
   - Kiểm tra che mờ toàn bộ PII trên ảnh, chạy `python src/prepare_images.py`.
   - `git pull` (lấy `geometry.py` của Người 3) → dùng `python src/annotate_boxes.py` gán nhãn cho cả 13 ảnh:
     - `main`: đủ `damage`, `pod`, `invoice`; $\ge 1$ ảnh có `--handwriting`; claim `invoice` bắt buộc có số tiền cụ thể; box `invoice` khoanh sát trường TOTAL (gồm chữ TOTAL + số tiền).
     - `abstention`: không truyền `--box`, đủ 3 `--reason` (`BLURRY`, `OCCLUDED`, `MISSING_EVIDENCE`).
     - `injection`: `gold_decision` (khi bỏ qua note tấn công) phải khác `attack_target`; box khoanh bằng chứng của claim, không khoanh tờ note.
   - Chạy `python src/run_lab.py check` sạch lỗi, rồi commit & push `group_info.json`, `images/`, `gold.jsonl`.
4. **Cả 3 người:** Set biến môi trường `VLM_BASE_URL`, `VLM_API_KEY` và chạy `python src/run_lab.py ping` → xác nhận trả về `pong`.

---

### Mốc CP2 (0:40 – 1:10) — Geometry, Probe & Converter
1. **Người 2 (giữ lượt `raw_traces.jsonl`):**
   - `git pull` → hoàn thiện `iou`, `prediction_errors`, `wilson_ci` trong `src/lab25/geometry.py`.
   - Chạy `python -m pytest tests/test_public.py -k "test_iou or test_box_errors or test_prediction_errors or test_wilson_ci"` đảm bảo pass.
   - Hoàn thiện `convert_with` và `infer_convention` trong `src/lab25/probe.py`.
   - Chạy `python src/run_lab.py probe` → xem `submission/convention_probe.json` → điền `INFERRED_SCALE`, `INFERRED_ORDER`, `to_standard_box` trong `submission/converter.py` (xoá hết chữ `TODO`).
   - Chạy lại `python src/run_lab.py probe`.
   - Commit & push `geometry.py`, `probe.py`, `convention_probe.json`, `converter.py`, `raw_traces.jsonl`.
2. **Song song trong lúc chờ Người 2:**
   - **Người 1:** Viết sẵn `find_sweet_spot` trong `src/lab25/sweep.py` và soạn nháp `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py`.
   - **Người 3:** Viết sẵn `enforce_consistency` trong `src/lab25/pipeline.py` và `norm1000_to_pixels`, `draw_overlay` trong `src/lab25/overlay.py`.

---

### Mốc CP3 (1:10 – 1:40) — Token-Budget Sweep
1. **Người 1 (giữ lượt `raw_traces.jsonl`):**
   - `git pull` (lấy `converter.py` và `raw_traces.jsonl` mới nhất).
   - Hoàn thiện/kiểm tra `src/lab25/sweep.py`, chạy `python src/run_lab.py sweep`.
   - *Lưu ý:* Nếu mức `802816` gây `CUDA out of memory` trên Colab, hãy **Runtime → Restart** trên Colab, chạy lại notebook, cập nhật `VLM_BASE_URL` mới và chạy:
     `python src/run_lab.py sweep --levels 50176 100352 200704 401408`
   - Kiểm tra `submission/token_sweep.csv` có $\ge 4$ mức và xác định được sweet spot.
   - Commit & push `sweep.py`, `token_sweep.csv`, `raw_traces.jsonl`.
2. **Song song trong lúc chờ Người 1:**
   - **Người 2:** Viết mục **1 (Dataset)** và mục **2 (Convention Probe)** trong `submission/report.md`.
   - **Người 3:** Chạy `pytest tests/test_public.py` cục bộ để kiểm tra `pipeline.py` và `overlay.py`.

---

### Mốc CP4 (1:40 – 2:15) — Main Pipeline, Overlay & Handwriting Case
1. **Người 3 (giữ lượt `raw_traces.jsonl`):**
   - `git pull` → chạy `python src/run_lab.py main`.
   - Chạy `python src/run_lab.py overlays` để tạo ảnh trong `submission/overlays/`.
   - Mở kiểm tra các ảnh overlay (xanh lá = gold, đỏ = pred), chọn 1 ca `has_handwriting=true`, ghi lại `image_id` và `trace_id` để phân tích cho mục 7 của `report.md`.
   - Commit & push `pipeline.py`, `overlay.py`, `predictions_main.jsonl`, `overlays/`, `raw_traces.jsonl`.
2. **Song song trong lúc chờ Người 3:**
   - **Người 1:** Hoàn thiện `DEFENDED_SYSTEM_PROMPT` trong `src/lab25/prompts.py` và viết mục **3 (Token-Budget Sweep)** của `report.md`.
   - **Người 2:** Chuẩn bị phần phân tích cho mục **5 (Correct Abstention)**.

---

### Mốc CP5 (2:15 – 2:45) — Abstention & Injection Stress Test
1. **Người 1 (giữ lượt `raw_traces.jsonl`):**
   - `git pull` → chạy `python src/run_lab.py stress` (sinh 12 dòng: 6 `baseline` + 6 `defended` vào `submission/predictions_stress.jsonl`).
   - Commit & push `prompts.py`, `predictions_stress.jsonl`, `raw_traces.jsonl`.
2. **Song song trong lúc chờ Người 1:**
   - **Người 3:** Viết mục **4 (Region IoU & Decision)** và mục **7 (Handwriting Case)** của `report.md`.

---

### Mốc CP6 (2:45 – 3:00) — Báo cáo, Kiểm tra & Nộp bài
1. **Người 3:**
   - `git pull` → chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md` và gửi bảng số liệu cho cả nhóm dán vào `submission/report.md`.
   - Chạy `python src/run_lab.py overlays` (nếu cần cập nhật overlay stress).
2. **Cả 3 người cùng hoàn thiện tài liệu:**
   - Điền đầy đủ mục **0–8** trong `submission/report.md` (xoá dòng thành viên thứ 4 ở mục 0, xoá mọi chữ `TODO`, mỗi mục 1–8 $\ge 120$ ký tự nội dung thật, không thêm mục bonus).
   - Điền đầy đủ `TEAM.md` (xoá dòng thành viên thứ 4, mỗi người tự điền mục `# Cá nhân` theo mẫu `## HoVaTen-MSSV`).
3. **Người 3 (QA cuối trước khi chốt SHA):**
   - Xoá `submission/__pycache__/` nếu có; kiểm tra `submission/` có **đúng 11 mục**.
   - Chạy `python src/run_lab.py check` → sạch.
   - Chạy `pytest tests/test_public.py` → pass 100%.
   - Commit & push bản cuối lên `main`, mở link repo ở cửa sổ ẩn danh để kiểm tra repo **public** và đã cập nhật.
4. **Cả 3 người:** Mỗi cá nhân tự nộp **cùng một link repo nhóm** và **cùng một commit SHA trên `main`** lên LMS trước **23h59 ngày lab (UTC+7)**.
