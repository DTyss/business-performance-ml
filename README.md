# business-performance-ml

Phân tích và dự báo hiệu quả kinh doanh bằng học máy trên bộ dữ liệu bán lẻ Global Superstore
(51.290 dòng hàng tại 147 quốc gia, giai đoạn 2011–2014). Đây là dữ liệu mẫu của một công ty hư cấu, dùng
cho học tập. Project gồm phân tích khám phá và kiểm định các yếu tố ảnh hưởng, mô hình dự đoán biên lợi
nhuận, mô hình cảnh báo dòng hàng có nguy cơ không có lãi, giải thích mô hình bằng SHAP, dự báo doanh thu
theo tháng và một dashboard Streamlit.

Dashboard chạy trực tuyến tại https://business-performance-ml.streamlit.app (lần mở đầu có thể mất khoảng
một phút để máy chủ khởi động lại).

| Bài toán | Biến mục tiêu | Mô hình chọn | Kết quả trên tập kiểm tra | Notebook |
|---|---|---|---|---|
| Hồi quy | `Profit Margin` | XGBoost | R² = 0,9829 | `06`, `07` |
| Phân loại | `Is Profitable` | LightGBM | PR-AUC = 0,9934, ngưỡng 0,215 | `10` |
| Dự báo | Doanh thu tháng | Holt-Winters cộng trên log | MAPE = 6,15% | `09` |

Hai mô hình hồi quy và phân loại dùng chung 39 đặc trưng (`src/features.py`), đã loại các cột gây rò rỉ
dữ liệu như `Sales`, `Profit` và `Shipping Cost`. Lợi nhuận trong dữ liệu theo đúng công thức
biên = 1 − (1 − biên gốc) / (1 − chiết khấu), nên công thức này không cần học máy đã đạt R² = 0,9830; đây
là mốc so sánh của mọi mô hình.

## 1. Dữ liệu

Tệp gốc `data/raw/Global_Superstore2.csv` (Kaggle, giấy phép ODbL) được giữ nguyên, chỉ đọc. Nguồn, mã băm
MD5 và mô tả các cột nằm trong [`data/raw/DATASET.md`](data/raw/DATASET.md). Dữ liệu đã làm sạch do
notebook `02` tạo ra ở `data/processed/superstore_clean.csv`, đồng thời nạp vào cơ sở dữ liệu SQLite
`data/processed/superstore.db` mà dashboard đọc. Mô hình đã huấn luyện nằm trong `models/`.

Cơ sở dữ liệu có hai bảng: `dong_hang` (các dòng hàng đã làm sạch, `Row ID` không trùng) và
`lich_su_cap_nhat` (mỗi lần khởi tạo, nhập thêm dữ liệu hay huấn luyện lại: thời điểm, nguồn, số dòng đọc,
thêm, trùng, bị loại). Dữ liệu bán hàng mới, cùng dạng với tệp gốc, được thêm bằng công cụ cập nhật:

```bash
python tools/cap_nhat_du_lieu.py tep_moi.csv              # nhập một hoặc nhiều tệp
python tools/cap_nhat_du_lieu.py --thu-muc data/moi       # nhập mọi tệp đặt trong thư mục chờ
python tools/cap_nhat_du_lieu.py --thu-muc data/moi --huan-luyen-lai
python tools/cap_nhat_du_lieu.py --lich-su                # xem lịch sử cập nhật
```

Mỗi tệp được làm sạch bằng đúng các bước của notebook `02` (hàm `lam_sach` trong `src/lam_sach.py`); dòng
không đạt điều kiện chất lượng được ghi ra `bi_loai/` để xem lại, dòng có `Row ID` đã có thì bỏ qua, tệp đã
nhập được chuyển sang `da_nhap/`. Tùy chọn `--huan-luyen-lai` học lại hai mô hình trên toàn bộ dữ liệu với
siêu tham số và ngưỡng cảnh báo đã chọn ở notebook `07` và `10` (bản cũ lưu ở `models/cu/`). Dashboard tự
nhận dữ liệu mới ở lần tải trang kế tiếp; phần mô hình chỉ dùng các dòng đã được học cho tới khi huấn luyện
lại. Để cập nhật định kỳ, hẹn giờ chạy lệnh `--thu-muc` mỗi tháng, ví dụ trên Windows:

```bash
schtasks /create /tn CapNhatDuLieu /sc monthly /d 1 /st 02:00 /tr "python <đường dẫn project>\tools\cap_nhat_du_lieu.py --thu-muc <đường dẫn project>\data\moi"
```

hoặc trên Linux thêm dòng `0 2 1 * * cd <đường dẫn project> && python tools/cap_nhat_du_lieu.py --thu-muc data/moi`
vào `crontab`. Chạy lại notebook `02` sẽ tạo lại cơ sở dữ liệu từ tệp gốc.

## 2. Cài đặt

Cần Python 3.12 (khuyên dùng Anaconda). Mở Anaconda Prompt, vào thư mục project rồi chạy:

```bash
conda create -n datn python=3.12 -y
conda activate datn
pip install -r requirements.txt
python -m ipykernel install --user --name business-performance-ml --display-name "Python (business-performance-ml)"
```

Phiên bản các thư viện được ghim trong `requirements.txt`.

## 3. Chạy dashboard

```bash
python -m streamlit run dashboard/app.py
```

Mở trình duyệt tại `http://localhost:8501`. Dashboard là một trang cuộn gồm phần mở đầu (mục tiêu, dữ
liệu, quy trình, kết quả chính) và sáu mục: tổng quan, lãi lỗ theo từng nhóm, chiết khấu và biên gốc, mô
hình học máy, dự đoán một dòng hàng, dự báo doanh thu. Ở mục dự đoán, chọn sản phẩm, nơi bán, số lượng và
chiết khấu để xem biên lợi nhuận dự đoán kèm khoảng sai số thường gặp ở mức chiết khấu đó, con số theo
công thức kế toán, xác suất không có lãi và phần giải thích SHAP. Khung "Giảm giá có đáng không?" cho nhập
mức bán thêm dự kiến khi giảm giá (dữ liệu mẫu không có phản ứng của người mua) để so lợi nhuận với lúc
không giảm giá. Mục dự báo có thêm đánh giá cuốn chiếu ở 24 mốc, so Holt-Winters với hai cách tính đơn
giản. Công tắc "Giao diện tối" ở đầu trang đổi sang nền tối (địa chỉ `?giao_dien=toi`). Nút
chọn "Tiếng Việt / English" ở đầu trang đổi toàn bộ chữ, nhãn và biểu đồ sang tiếng Anh (địa chỉ
`?lang=en`); số được viết theo kiểu Anh (dấu chấm thập phân). Các lựa chọn đang có được giữ nguyên khi
đổi ngôn ngữ.

## 4. Notebook

Chạy theo thứ tự số vì notebook sau dùng kết quả của notebook trước. Biểu đồ của notebook `NN` được lưu
vào `reports/figures/` với tiền tố `NN_`.

| Notebook | Nội dung |
|---|---|
| `00_setup_check.ipynb` | Kiểm tra môi trường và thư viện |
| `01_data_audit.ipynb` | Kiểm tra dữ liệu gốc |
| `02_preprocessing.ipynb` | Tiền xử lý, tạo dữ liệu sạch và cơ sở dữ liệu SQLite |
| `03_eda.ipynb` | Phân tích khám phá |
| `04_factor_analysis.ipynb` | Kiểm định các yếu tố ảnh hưởng |
| `05_problem_design.ipynb` | Thiết kế bài toán, đo và xử lý rò rỉ dữ liệu |
| `06_models_baseline.ipynb` | Linear Regression, Random Forest |
| `07_models_boosting.ipynb` | XGBoost, LightGBM, chọn mô hình hồi quy |
| `08_shap_explain.ipynb` | Giải thích mô hình bằng SHAP |
| `09_forecasting.ipynb` | Dự báo doanh thu theo tháng, đánh giá cuốn chiếu nhiều mốc |
| `10_models_classification.ipynb` | Phân loại lãi/lỗ và chọn ngưỡng cảnh báo |

## 5. Cấu trúc thư mục

```
business-performance-ml/
├── requirements.txt      # Phiên bản thư viện đã ghim
├── data/
│   ├── raw/              # Dữ liệu gốc, chỉ đọc
│   ├── processed/        # Dữ liệu đã làm sạch (CSV) và cơ sở dữ liệu SQLite superstore.db
│   └── moi/              # Thư mục chờ: đặt tệp dữ liệu mới vào đây để công cụ cập nhật nhập
├── notebooks/            # Notebook đánh số theo thứ tự chạy
├── src/
│   ├── config.py         # Đường dẫn, hằng số, danh sách cột gây rò rỉ
│   ├── checks.py         # Bộ rà soát dữ liệu chạy cuối các notebook 02 đến 10
│   ├── lam_sach.py       # Các bước làm sạch của notebook 02, dùng lại khi nhập dữ liệu mới
│   ├── csdl.py           # Cơ sở dữ liệu SQLite: tạo, đọc, thêm dòng, lịch sử cập nhật
│   ├── du_bao.py         # Các cách dự báo và đánh giá cuốn chiếu (notebook 09 và dashboard)
│   ├── features.py       # Tập đặc trưng và cách chia train/test dùng chung
│   └── viz.py            # Bảng màu và định dạng biểu đồ dùng chung
├── models/               # Mô hình đã huấn luyện
├── dashboard/
│   ├── app.py            # Ứng dụng Streamlit
│   ├── giao_dien.py      # Màu (sáng, tối), chữ và các khối giao diện dùng chung
│   └── kiem_tra_app.py   # Kiểm tra logic và giao diện của dashboard
├── tools/
│   ├── cap_nhat_du_lieu.py   # Nhập dữ liệu mới vào cơ sở dữ liệu, huấn luyện lại mô hình
│   ├── tai_tao.py            # Chạy lại toàn bộ notebook và so kết quả trước/sau
│   ├── doi_chieu_so_lieu.py  # Tính lại số liệu từ dữ liệu gốc và so với README, DATASET
│   └── kiem_tra_toan_bo.py   # Gộp các bước kiểm tra vào một lệnh
├── reports/
│   ├── figures/          # Biểu đồ do notebook tạo
│   └── tai_tao/          # Tạo ra khi chạy tools/tai_tao.py (không đưa lên GitHub)
└── .streamlit/
    └── config.toml       # Màu chủ đề Streamlit
```

## 6. Kiểm tra và chạy lại

```bash
python tools/kiem_tra_toan_bo.py      # đối chiếu số liệu, kiểm tra dashboard, kiểm tra tệp kết quả
python tools/tai_tao.py truoc         # lưu kết quả hiện tại của 11 notebook
python tools/tai_tao.py chay          # chạy lại từng notebook bằng kernel mới (khoảng 11 phút)
python tools/tai_tao.py sau           # so từng dòng kết quả và mã băm tệp với bản đã lưu
```

Các notebook dùng hạt giống ngẫu nhiên cố định, nên chạy lại cho kết quả giống hệt; kết quả so sánh được
ghi vào `reports/tai_tao/so_sanh.md`.
