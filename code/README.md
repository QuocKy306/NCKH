# Mã phân tích

Mỗi thư mục chạy độc lập; lệnh chạy từ chính thư mục đó (ví dụ `cd sh && python prep.py`).
Dữ liệu được đọc từ `../../data/` (hoặc từ biến môi trường `CGMACROS_DIR`, `SHANGHAI_DIR`).

| Thư mục | Nội dung | Chương |
|---|---|---|
| `co_ban/` | `gi_model.py` (mô hình, cân bằng, tuyến tính hóa, đường Hopf, tích phân Runge–Kutta có trễ), `scans.py` (quét tham số → `scan_cache.npz`) | 2–4 |
| `dieu_khien/` | `gi_control.py` (thư viện hệ kín ba độ trễ), `compute_thresholds.py` (ngưỡng độ lợi), `make_ctrl_figs.py` | 5 |
| `cgm/` | `cgm_data.py`, `cgm_model.py`; phân tích đêm, hiệu chỉnh, dự báo bữa ăn | 6 |
| `sh/` | `sh_data.py`, `sh_model.py`, `prep.py`; hiệu chỉnh, dự báo, phân tích cầu nối `bridge.py` | 6 |

## Thứ tự chạy lại toàn bộ (khoảng 1 giờ trên một lõi CPU)
1. `co_ban/`: `python scans.py` — quét tham số, tạo `scan_cache.npz`.
2. `dieu_khien/`: `python compute_thresholds.py` (tạo `thresholds.json`), rồi `python make_ctrl_figs.py` (vẽ hình và ghi `ctrl_results.json`); `gi_control.py` là thư viện dùng chung.
3. `cgm/`: `run_nights.py` → `power.py` → `run_meals.py` → `run_meals2.py`.
4. `sh/`: `prep.py` → `run_validation.py` → `run_anchored_noleak.py` → `run_adapt.py` → `bridge.py` (cần kết quả của bước 3).
5. `../code_hinh/ve_tat_ca_hinh.py` — vẽ lại toàn bộ hình vào `../hinh/`.

`make_figures.py`, `make_cgm_figs.py`, `make_sh_figs.py` và `run_anchored.py` là mã của các phiên bản trước,
giữ lại để đối chiếu; hình của báo cáo hiện tại do `../code_hinh/` vẽ.
