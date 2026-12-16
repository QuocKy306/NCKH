# Phân tích động lực học mô hình Glucose–Insulin dựa trên dữ liệu thực nghiệm

**Phản hồi trễ · Động học bão hòa · Tín hiệu glucose định kỳ**

Báo cáo nghiên cứu khảo sát hệ phương trình vi phân trễ (Delay Differential Equations – DDE) mô tả vòng phản hồi sinh lý glucose–insulin. Nghiên cứu kết hợp phân tích toán học, mô phỏng số và đối chiếu định tính/định lượng với dữ liệu theo dõi glucose liên tục (CGM) từ hai bộ dữ liệu công khai: **CGMacros** và **ShanghaiT2DM**, với tổng cộng 145 đối tượng.

> **Phạm vi khoa học:** Nghiên cứu tập trung vào phân tích toán học, mô phỏng số và đối chiếu dữ liệu đã khử định danh. Đây không phải nghiên cứu can thiệp lâm sàng; không thiết kế phác đồ điều trị và không đưa ra tuyên bố về hiệu quả hoặc độ an toàn lâm sàng của chiến lược điều trị.

## Thông tin nghiên cứu

| Hạng mục | Thông tin |
|---|---|
| Học phần | Phương pháp nghiên cứu khoa học |
| Ngành / Lớp | Khoa học dữ liệu – DDU1231 |
| Khoa | Toán – Ứng dụng, Trường Đại học Sài Gòn |
| Giảng viên phụ trách | TS. Trương Hoàng Huy |
| Năm thực hiện | 2026 |

### Thành viên và phân công

| STT | Họ và tên | MSSV | Nhiệm vụ chính |
|---:|---|---|---|
| 1 | Nguyễn Quốc Kỳ | 3123580020 | Giới thiệu đề tài; xây dựng mô hình toán và trình bày chứng minh |
| 2 | Nguyễn Hiếu Ngân | 3123580027 | Giới thiệu dữ liệu; thực hiện 80% phần minh họa đồ thị |
| 3 | Nguyễn Đức Quang | 3123580037 | Thực hiện 20% phần minh họa đồ thị; kết luận; giới thiệu ứng dụng Dashboard |

---

## 1. Động lực và mục tiêu nghiên cứu

Hệ điều hòa glucose–insulin vận hành thông qua cơ chế phản hồi âm có độ trễ sinh lý. Mô hình xét độ trễ trong bài tiết insulin từ tụy (`τ_I`), tác động điều hòa glucose của gan (`τ_G`), cùng các đáp ứng bão hòa dạng Hill. Trong một số miền tham số, phản hồi âm kết hợp độ trễ có thể tạo ra dao động ultradian với chu kỳ ở thang thời gian khoảng 80–180 phút.

Báo cáo kế thừa và đối chiếu mô hình hai độ trễ tham chiếu của Ruschel & Huard (2023, 2025), tập trung vào bốn hướng:

1. **Hoàn chỉnh giải tích:** Chứng minh tính đặt chỉnh của hệ (tồn tại, duy nhất, tính dương và bị chặn toàn cục), tính duy nhất của cân bằng dương; thiết lập phương trình đặc trưng đầy đủ.
2. **Tái lập và kiểm chứng số:** Tái lập các kịch bản mô phỏng gồm nhịn ăn, truyền glucose hằng, truyền bật/tắt tuần hoàn và các miền đồng bộ hóa.
3. **Phản hồi điều khiển có trễ đo:** Bổ sung luật truyền insulin tĩnh mạch bão hòa theo glucose đo được có độ trễ đo `τ_m`; phân tích điều kiện an toàn và ổn định của hệ kín ba độ trễ.
4. **Đối chiếu dữ liệu thực nghiệm:** Kiểm tra các dự đoán trên dữ liệu CGM từ CGMacros và ShanghaiT2DM; phân biệt giả thuyết xác nhận GT1 với các giả thuyết khám phá GT2–GT4.

## 2. Cấu trúc báo cáo

| Phần | Nội dung |
|---|---|
| Chương 1 | Giới thiệu, cơ sở sinh lý, tổng quan nghiên cứu, khoảng trống, mục tiêu và câu hỏi nghiên cứu CH1–CH3 |
| Chương 2 | Hệ DDE hai độ trễ cho glucose `G(t)` và insulin `I(t)`; các hàm Hill `f₁,…,f₅`; quy ước đơn vị; chứng minh nghiệm dương, bị chặn và cân bằng duy nhất |
| Chương 3 | Tuyến tính hóa quanh cân bằng, phương trình đặc trưng, điều kiện ổn định độc lập độ trễ `P + Q < α₀`, đường phân nhánh Hopf trong mặt phẳng `(τ_I, τ_G)` và ảnh hưởng tham số |
| Chương 4 | Giải số bằng RK4 kết hợp nội suy Hermite bậc ba, biên dịch Numba; tái lập hình mô phỏng; khảo sát phân nhánh Hopf, truyền glucose hằng và đồng bộ hóa |
| Chương 5 | Hệ kín ba độ trễ với luật điều khiển insulin bão hòa `u(t) = κ(G(t−τ_m))`; độ lợi vòng tĩnh `R_k`; ổn định và xung đột giữa ràng buộc an toàn với ổn định |
| Chương 6 | Đối chiếu CGMacros và ShanghaiT2DM: dao động nhịn ăn (GT1), vòng gan `Q/α₀`, tốc độ hồi phục (GT2), chỉ dấu tiết insulin/C-peptide (GT3), khả năng dự báo (GT4) |
| Chương 7 | Tổng hợp kết quả, đánh giá mục tiêu, hạn chế, hướng phát triển và kết luận |
| Phụ lục A | Chứng minh cho hệ kín có điều khiển: tính đặt chỉnh, dải chặn lặp, ổn định theo độ trễ, khoảng độ lợi, mất ổn định vòng gan, mở rộng PI và phương pháp số |
| Phụ lục B | Đối chiếu các hiệu chỉnh so với đồ án gốc và bản thảo tham chiếu |
| Phụ lục C | Hồ sơ tái lập mô phỏng, kiểm tra dữ liệu, ước lượng carbohydrate và cấu trúc mã nguồn |

## 3. Kết quả chính

### 3.1. Phân tích lý thuyết và mô phỏng động lực học

- **Tính chất nghiệm và cân bằng:** Với lịch sử liên tục không âm trên `[-r, 0]` (dương tại thời điểm đầu) và đầu vào glucose không âm, bị chặn, báo cáo thiết lập nghiệm tồn tại duy nhất, dương và bị chặn toàn cục. Với đầu vào hằng, hệ có một điểm cân bằng dương duy nhất.
- **Ranh giới dao động hai độ trễ:** Khi không có độ trễ, cân bằng ổn định. Với bộ tham số tham chiếu và trạng thái nhịn ăn (`G_in = 0`), đường Hopf nối từ `τ_G ≈ 22,3 phút` tại `τ_I = 0` đến `τ_I ≈ 17,9 phút` tại `τ_G = 0`. Ranh giới là đường cong trong mặt phẳng hai độ trễ, không thể giản lược thành một ngưỡng tổng độ trễ cố định.
- **Dao động và đồng bộ hóa:** Tại `(τ_I, τ_G) = (5, 20) phút` trong trạng thái nhịn ăn, mô phỏng cho chu kỳ khoảng **132,35 phút** (xấp xỉ 2,21 giờ), glucose nằm trong khoảng **73,4–94,5 mg/dL**. Báo cáo mô tả biên độ tăng theo căn bậc hai khoảng cách tới ngưỡng Hopf, phù hợp với phân nhánh siêu tới hạn.
- **Tác động của truyền glucose:** Truyền glucose hằng làm dịch chuyển đường Hopf; truyền bật/tắt tuần hoàn tạo các miền khóa pha dạng lưỡi gắn với các bội của chu kỳ nội sinh `T₀`.

### 3.2. Điều khiển insulin có phản hồi trễ đo

- Khi bổ sung phản hồi insulin tĩnh mạch với trễ đo `τ_m`, hệ kín có ba độ trễ và độ lợi vòng tĩnh `R_k`.
- Điều kiện `R_k < 1` được báo cáo là bảo đảm ổn định địa phương của cân bằng với mọi bộ ba độ trễ không âm.
- Khi `R_k ≥ 1`, độ lợi tới hạn có thể giảm khi trễ đo tăng. Nếu độ nhạy gan lớn hơn độ nhạy mô (`b > a₁₂`), độ lợi đủ lớn có thể gây mất ổn định.
- Trong kịch bản bộ điều khiển logistic đối xứng, yêu cầu an toàn tĩnh chống hạ đường huyết và yêu cầu ổn định trên toàn dải dinh dưỡng có thể xung đột. Bão hòa cũng có thể tạo chu trình giới hạn biên độ lớn sớm hơn dự đoán tuyến tính.
- Các ngưỡng độ lợi trong báo cáo chỉ có ý nghĩa trong đơn vị của mô hình chưa được hiệu chỉnh thành thang tác dụng insulin lâm sàng.

### 3.3. Đối chiếu dữ liệu CGM

| Giả thuyết | Kết quả được báo cáo | Diễn giải |
|---|---|---|
| **GT1 – Dao động nhịn ăn** | Bị bác bỏ trong kiểm tra dữ liệu được mô tả | Trên 421 đêm CGM của 44 người thuộc CGMacros, dao động đều chu kỳ khoảng 2,2 giờ không xuất hiện ở nhóm khỏe mạnh (0/15). Phép thử Lomb–Scargle so với nhiễu đỏ có độ nhạy khoảng 92% tại biên độ 21 mg/dL. |
| **GT2 – Tốc độ hồi phục** | Ủng hộ một phần | Trên ShanghaiT2DM, tương quan hạng riêng phần là `ρ = 0,28; p = 0,042`; trên CGMacros, `ρ = 0,15; p = 0,355`, không rõ rệt. |
| **GT3 – Đường cong tiết insulin** | Ủng hộ ở mức khám phá | Chỉ số tiết insulin suy ra từ mô hình tại glucose 200 mg/dL tương quan âm với HbA1c (`ρ = −0,51; p = 0,002`) và giữ tương quan riêng phần sau khi kiểm soát chỉ số tính tay đơn giản. |
| **GT4 – Dự báo glucose cá thể** | Không được ủng hộ | Mô hình không dự báo tốt hơn dự báo trung bình theo từng người hoặc vượt trội rõ rệt các mốc đơn giản trong dự báo ngắn hạn. |

**Lưu ý diễn giải:** Các kết quả trên là kết quả được báo cáo trong tài liệu nghiên cứu. Tương quan không chứng minh quan hệ nhân quả; các kết quả khám phá không nên được diễn giải như bằng chứng xác nhận lâm sàng.

## 4. Dữ liệu nghiên cứu

### 4.1. CGMacros

- Phiên bản được nêu: **v1.0.0**.
- 45 đối tượng: 15 người khỏe mạnh, 16 người tiền đái tháo đường và 14 người đái tháo đường type 2.
- Theo dõi đồng thời bằng Dexcom G6 (chu kỳ 5 phút) và FreeStyle Libre (chu kỳ 15 phút) trong khoảng 10 ngày.

### 4.2. ShanghaiT2DM

- 100 người đái tháo đường type 2 điều trị nội trú, với 109 lượt theo dõi.
- CGM chu kỳ 15 phút trong 3–14 ngày.
- Có nhật ký ăn, liều insulin bơm/tiêm và xét nghiệm glucose, insulin, C-peptide lúc đói và 2 giờ sau ăn.
- Theo tài liệu, tệp tổng hợp được sinh bởi mô hình ngôn ngữ trong bản sao mạng đã được loại bỏ hoàn toàn.

## 5. Mã nguồn và tái lập

Tài liệu mô tả các mô-đun chính như sau:

| Thành phần | Tệp / thư mục được nêu | Chức năng |
|---|---|---|
| Mô hình cốt lõi | `gi_model.py` | Hàm Hill, cân bằng, tuyến tính hóa, phương trình đặc trưng, đường Hopf, hoành độ phổ và tích phân DDE RK4 + nội suy Hermite/Numba |
| Quét tham số và hình mô phỏng | `scans.py`, `make_figures.py`, `paper_figs.py`, `review_fixes.py` hoặc `source/code_hinh/ve_tat_ca_hinh.py` | Quét tham số và tạo hình |
| Điều khiển | `gi_control.py`, `make_ctrl_figs.py` và các mô-đun trong `source/code/` | Phân tích hệ kín và điều khiển |
| CGM | Gói `cgm/` | `cgm_data.py`, `cgm_model.py`, `run_nights.py`, `power.py`, `run_meals2.py`, `make_cgm_figs.py` |
| ShanghaiT2DM | Gói `sh/` | `sh_data.py`, `sh_model.py`, `prep.py`, `run_validation.py`, `run_anchored_noleak.py`, `run_adapt.py`, `bridge.py`, `make_sh_figs.py` |

### 5.1. Môi trường

Tài liệu hiện nêu các thư viện tính toán và trực quan hóa:

```bash
pip install numpy scipy matplotlib numba
```

### 5.2. Chạy mô phỏng cơ bản

```bash
python3 scans.py
python3 make_figures.py
```

### 5.3. Thiết lập đường dẫn dữ liệu

Trước khi chạy các script phân tích CGM và ShanghaiT2DM, thiết lập biến môi trường theo vị trí dữ liệu trên máy:

```bash
export CGMACROS_DIR="/path/to/CGMacros"
export SHANGHAI_DIR="/path/to/ShanghaiT2DM"
```

Sau đó chạy các script phân tích tương ứng trong gói `cgm/` và `sh/` theo hướng dẫn của từng script.

> **Ghi chú tái lập:** Danh sách tệp và lệnh chạy ở trên được chép theo mô tả trong tài liệu nghiên cứu. Cần đối chiếu với cấu trúc mã nguồn thực tế trước khi xem đây là hướng dẫn chạy đã được kiểm thử. README này không khẳng định rằng các lệnh đã chạy thành công trong môi trường sạch.

## 6. Hạn chế và phạm vi diễn giải

1. Dữ liệu CGM quan sát không thay thế được thiết kế can thiệp để xác lập quan hệ nhân quả.
2. Dữ liệu điều trị thường quy có thể thiếu kích thích đủ thông tin để nhận dạng động lực học nội tại; liều insulin thường gắn với bữa ăn và phác đồ.
3. Kết quả phụ thuộc giả định mô hình, lựa chọn tham số và quy trình tiền xử lý dữ liệu.
4. Các chỉ số suy ra từ mô hình, đặc biệt chỉ số tiết insulin, cần được xem là đại lượng mô hình hóa chứ không mặc nhiên là phép đo sinh lý trực tiếp.
5. Không sử dụng các kết quả mô phỏng hoặc tương quan trong báo cáo để đưa ra quyết định điều trị cá nhân.

## 7. Hướng phát triển

- Mở rộng phân tích độ nhạy và độ bất định tham số, đặc biệt với các tham số điều hòa gan và mô.
- Đánh giá độ bền của kết quả trên các nhóm đối tượng và các quy trình tiền xử lý CGM khác nhau.
- Phân biệt rõ kiểm định xác nhận và phân tích khám phá; kiểm soát vấn đề kiểm định nhiều giả thuyết.
- Cải thiện khả năng nhận dạng mô hình bằng dữ liệu có thông tin về bữa ăn, carbohydrate, insulin và C-peptide đồng bộ theo thời gian.
- Đánh giá dự báo ngoài mẫu và so sánh với các mốc dự báo đơn giản trên cùng giao thức.
- Công bố đầy đủ cấu hình môi trường, phiên bản thư viện, dữ liệu đầu vào được phép chia sẻ và quy trình tạo từng hình/bảng.

## 8. Tài liệu tham chiếu

- Ruschel & Huard (2023, 2025): các công trình mô hình tham chiếu được báo cáo sử dụng để kế thừa và đối chiếu.
- CGMacros (v1.0.0): bộ dữ liệu CGM được sử dụng trong phân tích.
- ShanghaiT2DM: bộ dữ liệu CGM bệnh nhân nội trú được sử dụng trong phân tích.

Thông tin thư mục đầy đủ (tên bài, tạp chí/hội nghị, DOI hoặc URL) chưa được cung cấp trong nội dung đầu vào; cần bổ sung từ bản thảo và nguồn dữ liệu gốc trước khi phát hành phiên bản học thuật cuối cùng.

---

*README được biên soạn từ phần mô tả nghiên cứu được cung cấp. Các con số và kết luận được trình bày như kết quả báo cáo trong tài liệu, không phải kết quả được xác minh độc lập trong lần cập nhật này.*
