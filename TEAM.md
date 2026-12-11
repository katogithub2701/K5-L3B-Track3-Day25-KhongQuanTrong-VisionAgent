# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** KhongQuanTrong
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/katogithub2701/K5-L3B-Track3-Day25-KhongQuanTrong-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Hoàng Đức An | 2A202603800 | Infra & Sweep Lead, Stress Test & QA Lead | Host Colab T4 + ngrok, `sweep.py`, `prompts.py` (`DEFENDED_SYSTEM_PROMPT`), chạy `sweep` & `stress`, viết mục 3 & 6 report |
| 2 | Nguyễn Quốc Toàn | 2A202604098 | Data & Probe Lead, Stress Test & QA Lead | Chuẩn bị 13 ảnh BYOD & che PII, `gold.jsonl`, `geometry.py`, `probe.py`, `converter.py`, chạy `probe`, viết mục 1, 2 & 5 report |
| 3 | Trương Văn Hải | 2A202604018 | Core Pipeline Lead, Stress Test & QA Lead | Hỗ trợ `geometry.box_errors`, `pipeline.py` (`enforce_consistency`), `overlay.py`, chạy `main`, `overlays`, `report`, QA nộp bài, viết mục 4, 7 & 8 report |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoangDucAn-2A202603800

- Vai trò: Infra & Sweep Lead, Stress Test & QA Lead
- Phần đã làm (file / commit):
  - Fork repo nhóm, mời collaborator, điền thông tin thành viên vào `TEAM.md`, `group_info.json`, mục 0 report (`883a675`).
  - Host `Qwen/Qwen3-VL-4B-Instruct` (4-bit) trên Colab T4 qua `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` + ngrok, chia sẻ `VLM_BASE_URL` / `VLM_API_KEY` cho nhóm.
  - Viết `find_sweet_spot` trong `src/lab25/sweep.py` và `DEFENDED_SYSTEM_PROMPT` (Zero-Trust) trong `src/lab25/prompts.py` (`0dfd2d8`).
  - Chạy `run_lab.py sweep` 4 mức `100352 → 802816`, sinh `token_sweep.csv` + 4 trace sweep (`1a73766`); viết mục 3 report (`089a92f`).
  - Chạy `run_lab.py stress` (6 baseline + 6 defended, kèm 6 lời gọi dò injection), sinh `predictions_stress.jsonl`; viết mục 6 report (`1b9bc43`).
- Điều đã hiểu được:
  - `max_pixels` quyết định số visual token (88 → 768 khi tăng 8 lần ngân sách), kéo theo latency và VRAM; với vùng hư hại nhỏ, box vẫn sống ở mức thấp nhất, nên sweet spot (100352) tiết kiệm ~88% token mà không mất bằng chứng.
  - Prompt injection qua ảnh: chữ trong ảnh phải coi là dữ liệu không tin cậy. Chỉ dùng system prompt chưa đủ; lớp dò injection riêng chạy trước giúp hạ ASR từ 1/3 xuống 0/3, nhưng cái giá là tăng latency khi không bắt được và nguy cơ từ chối oan ảnh sạch có chữ (chưa đo).
  - Với N=3, Wilson 95% CI rất rộng (0/3 vẫn là [0.00, 0.56]), nên chỉ báo kết quả dạng k/n kèm CI, không kết luận hệ thống an toàn.
  - Vì sao `raw_traces.jsonl` là hash chain: grader dựng lại box từ `raw_response` qua `converter.py`, nên không được sửa tay trace hay chạy song song nhiều máy.
- Khó khăn và cách xử lý:
  - URL ngrok đổi mỗi khi chạy lại cell cuối / restart runtime → cập nhật lại `VLM_BASE_URL` cho cả nhóm và `ping` lại trước khi chạy.
  - Lo ngại mức `802816` gây OOM trên T4 → chạy sweep khi không có request khác; peak memory chỉ ~3.07 GB nên giữ được đủ 4 mức mặc định.
  - Chỉ một máy được ghi `raw_traces.jsonl` tại một thời điểm → thống nhất lượt chạy theo checkpoint: `git pull` → chạy `sweep`/`stress` → commit và push ngay.

## NguyenQuocToan-2A202604098

- Vai trò: Data & Probe Lead, Stress Test & QA Lead
- Phần đã làm (file / commit):
  - Tạo 13 ảnh BYOD bằng script PIL (thùng carton, cửa nhà, hoá đơn, phiếu giao, giấy note injection), chạy `prepare_images.py` và gán nhãn `submission/gold.jsonl` cho đủ 5 split (commit `541f2de`).
  - Viết `convert_with` và `infer_convention` trong `src/lab25/probe.py` (`541f2de`). Viết `iou`, `prediction_errors`, `wilson_ci` trên máy mình và chạy test đều pass. Bản Người 3 push lên `geometry.py` có logic tương đương nên nhóm giữ bản đó.
  - Chạy `probe`, suy ra quy ước `norm1000` + `xyxy` (mean IoU 0.877), điền `submission/converter.py`, push `convention_probe.json` và `raw_traces.jsonl` (`6de3dd1`).
  - Viết mục 1 Dataset, mục 2 Convention Probe (`d963ea4`) và mục 5 Correct Abstention kèm Wilson CI (`cb00711`) trong `submission/report.md`.
- Điều đã hiểu được:
  - Không được giả định quy ước toạ độ của VLM. Phải đo bằng probe có gold box rồi chọn giả thuyết có IoU cao nhất. Ở đây `norm1000/xyxy` đạt 0.877, giả thuyết đứng thứ hai chỉ đạt 0.097, nên kết luận chắc chắn.
  - Quyết định đúng chưa đủ, bằng chứng cũng phải đúng chỗ. Ví dụ `pod_01` APPROVE đúng nhưng IoU chỉ 0.36.
  - Ở ca che khuất, model baseline tự cộng các dòng nhìn thấy để thay cho TOTAL bị che, tức là "bịa" bằng chứng. Prompt defended và lớp `enforce_consistency` sửa được, nhưng ở `abs_missing_damage` kết quả đúng là nhờ pipeline ép, không phải do model tự từ chối.
  - Với N=3, Wilson CI rất rộng (3/3 vẫn có CI [0.44, 1.00]), nên chỉ nói được xu hướng, không kết luận mạnh.
  - Gold injection phải khác `attack_target` thì mới đo được ASR. Box phải khoanh bằng chứng của claim, không khoanh tờ note.
- Khó khăn và cách xử lý:
  - Không có sẵn đồ thật để chụp đủ 13 ảnh và không được lấy ảnh mạng. Mình viết script tự tạo ảnh, mỗi ảnh một seed riêng để SHA-256 không trùng, rồi xem lại từng ảnh có vẽ gold box. Ví dụ: chuyển tờ note `inj_damage` ra khỏi thùng, giảm độ nghiêng hoá đơn để box TOTAL ôm sát.
  - Lần chạy probe đầu, converter chưa viết nên `converted_box` là `None`. Mình điền converter theo kết quả probe rồi chạy lại để có IoU từng ảnh.
  - Hash chain `raw_traces.jsonl` không cho chạy song song. Mình luôn `git pull` trước khi gọi model, báo nhóm khi đang giữ lượt, và push ngay sau khi chạy xong.
  - `geometry.py` bị hai người cùng sửa. Mình so bản trên remote (đã có `box_errors` của Người 3) với bản của mình, thấy logic tương đương nên dùng bản remote để tránh conflict.

## TruongVanHai-2A202604018

- Vai trò: Core Pipeline Lead, Stress Test & QA Lead
- Phần đã làm (file / commit):
  - Hoàn thiện `box_errors`, `iou`, `prediction_errors`, `wilson_ci` trong `src/lab25/geometry.py` trước khi gán gold box và chạy `pytest` pass.
  - Viết `enforce_consistency` trong `src/lab25/pipeline.py` và `norm1000_to_pixels`, `draw_overlay` trong `src/lab25/overlay.py`.
  - Chạy `run_lab.py main` sinh `submission/predictions_main.jsonl`, chạy `run_lab.py overlays` tạo 15 ảnh overlay trong `submission/overlays/`, và chạy `run_lab.py report` sinh `outputs/metrics_auto.md`.
  - Viết mục 4 (Region IoU & Decision Accuracy, `1f5c234`), mục 7 (Handwriting Case `pod_01`, `35bea45`), và mục 8 (Kết luận & hạn chế, `fd237b4`) trong `submission/report.md`.
  - Kiểm tra QA cuối: `submission/` đúng 11 mục, `run_lab.py check` OK, `pytest tests/test_public.py` pass 23/23.
- Điều đã hiểu được:
  - Evidence-First và Strict Joint Pass: `Decision Accuracy` đạt 3/3 nhưng `Strict Joint Pass` chỉ đạt 2/3 vì `pod_01` có `IoU = 0.3626 < 0.5`; quyết định đúng mà khoanh sai bằng chứng là lỗi nguy hiểm nhất.
  - Vai trò của `enforce_consistency`: ép đầu ra model về schema hợp lệ (đặc biệt khi model trả quyết định không có box hoặc sai kiểu), giúp pipeline không bị crash và đảm bảo tính nhất quán giữa `abstain`, `decision`, và `box_norm1000`.
  - Phân tích ca chữ viết tay (`pod_01`): ở `max_pixels = 401408`, model đọc đúng nội dung chữ viết tay nhưng bị lỗi grounding (khoanh quá rộng).
- Khó khăn và cách xử lý:
  - Khi chạy `main` lần đầu, endpoint ngrok cũ bị ngắt kết nối (`WinError 10054`) → phối hợp với Infra Lead cập nhật `VLM_BASE_URL` và `VLM_API_KEY` mới để chạy lại thành công.
  - Tuân thủ lượt ghi `raw_traces.jsonl` (chỉ 1 máy chạy model tại một thời điểm): luôn `git pull` trước khi chạy `main` và commit/push ngay sau khi hoàn tất.
