# THÔNG TIN BỘ DỮ LIỆU GỐC

> Toàn bộ số liệu dưới đây được tính ra bằng code trên chính file này, không chép từ mô tả trên Kaggle.
> Ngày kiểm tra: 06/09/2026.

---

> Lưu ý về bản chất dữ liệu: Tableau mô tả Superstore là dữ liệu của một công ty hư cấu dùng cho học tập.
> Phần thị trường Mỹ của tệp này có đúng 9.994 dòng, bằng bản Sample Superstore. Lợi nhuận tuân theo công thức
> biên = 1 − (1 − biên gốc) / (1 − chiết khấu), với biên gốc từ 0 đến 0,5 và gắn với từng mã sản phẩm; giá không
> đổi theo thời gian và số lượng bán không thay đổi theo chiết khấu. Vì vậy dữ liệu dùng tốt để luyện quy trình
> phân tích, nhưng kết luận không nên áp thẳng cho doanh nghiệp thật. Kiểm tra ở notebook 04.

## 1. Nguồn dữ liệu

| Mục | Giá trị |
|---|---|
| Tên bộ dữ liệu | Global Superstore |
| Nguồn chính thức (trích dẫn trong báo cáo) | Kaggle - *Global Super Store Dataset*, tác giả Apoorva Mahalingappa |
| URL | https://www.kaggle.com/datasets/apoorvaappz/global-super-store-dataset |
| Tên file | `Global_Superstore2.csv` |
| Định dạng | CSV, encoding `latin-1` (không phải UTF-8) |
| Dung lượng | 12.089.916 bytes = 12,09 MB (đúng bằng con số Kaggle hiển thị) |
| MD5 | `62CA5333AC0D45318433C72C2469C783` |
| Giấy phép | Open Database License (ODbL) - được phép dùng cho mục đích học thuật |
| Ngày lấy dữ liệu | 06/09/2026 |

Lý do chọn phiên bản này (trên Kaggle có hơn 10 bản Global Superstore khác nhau):
1. Đầy đủ 24 cột, có mặt toàn bộ 17 cột mà đề cương yêu cầu - nhiều bản khác (nhất là bản
   "Sample Superstore" chỉ có dữ liệu Mỹ, 9.994 dòng) thiếu `Market`, `Shipping Cost`, `Order Priority`.
2. Đầy đủ 51.290 dòng, phủ trọn 48 tháng liên tục 2011–2014.
3. Là bản được dùng nhiều nhất trên Kaggle (~53.600 lượt tải, ~208.000 lượt xem) → dễ đối chiếu
   với các nghiên cứu khác.
4. Có DOI citation trên Kaggle → trích dẫn học thuật chuẩn.
5. Giấy phép ODbL rõ ràng.

> Lưu ý khi tải lại: phải kiểm tra MD5 khớp với giá trị ở trên. Nếu khác → là phiên bản khác,
> không được dùng lẫn. Lệnh kiểm tra:
> ```
> certutil -hashfile "Global_Superstore2.csv" MD5
> ```

---

## 2. Số liệu thực tế (đã chạy kiểm tra)

| Mục | Giá trị |
|---|---|
| Số dòng | 51.290 |
| Số cột | 24 |
| `Order Date` sớm nhất | 01/01/2011 |
| `Order Date` muộn nhất | 31/12/2014 |
| Số tháng có dữ liệu | 48 tháng liên tục (4 năm, không đứt quãng) |
| Số quốc gia | 147 |
| Số thị trường (Market) | 7 - US, APAC, EU, Africa, EMEA, LATAM, Canada |
| Số khu vực (Region) | 13 |
| Số khách hàng (Customer ID) | 1.590 - mã này duy nhất, không bị dùng lại |
| Số mã sản phẩm (Product ID) | 10.292 |
| Số sản phẩm thật (tên khác nhau) | 3.788 |
| Số mã đơn hàng (Order ID) | 25.035 |
| Số đơn hàng thật (Order ID + Customer ID + Order Date) | 25.754 |
| Bản ghi trùng lặp hoàn toàn | 0 |
| Lỗi khi phân tích ngày tháng | 0 |

### Chỉ tiêu kinh doanh tổng quát

| Mục | Giá trị |
|---|---|
| Tổng doanh thu (Sales) | 12.642.501,91 |
| Tổng lợi nhuận (Profit) | 1.467.457,29 |
| Tỷ lệ dòng bị lỗ (Profit < 0) | 24,46% |
| Discount | từ 0 đến 0,85 - 27 mức khác nhau |

> Tỷ lệ 24,46% đơn hàng bị lỗ là điểm rất thuận lợi cho phần "phân tích yếu tố ảnh hưởng"
> và cho bài toán phân loại lãi/lỗ.

---

## 3. Danh sách cột

| # | Tên cột | Kiểu | Thiếu | Ghi chú |
|---|---|---|---|---|
| 1 | Row ID | int64 | 0 | Mã dòng, không dùng làm đặc trưng |
| 2 | Order ID | object | 0 | Mã đơn hàng |
| 3 | Order Date | object | 0 | Ngày đặt hàng - cần chuyển sang kiểu datetime |
| 4 | Ship Date | object | 0 | Ngày giao - cần chuyển sang kiểu datetime |
| 5 | Ship Mode | object | 0 | 4 giá trị: Same Day, First/Second/Standard Class |
| 6 | Customer ID | object | 0 | 1.590 khách hàng |
| 7 | Customer Name | object | 0 | Tên khách hàng |
| 8 | Segment | object | 0 | 3 giá trị: Consumer, Corporate, Home Office |
| 9 | City | object | 0 | |
| 10 | State | object | 0 | |
| 11 | Country | object | 0 | 147 quốc gia |
| 12 | Postal Code | float64 | 41.296 (80,51%) | Cột duy nhất thiếu nhiều - chỉ có với đơn hàng Mỹ. Nên loại bỏ. |
| 13 | Market | object | 0 | 7 thị trường |
| 14 | Region | object | 0 | 13 khu vực |
| 15 | Product ID | object | 0 | 10.292 mã - ứng với 3.788 tên sản phẩm khác nhau |
| 16 | Category | object | 0 | 3: Technology, Furniture, Office Supplies |
| 17 | Sub-Category | object | 0 | 17 nhóm |
| 18 | Product Name | object | 0 | |
| 19 | Sales | float64 | 0 | Doanh thu |
| 20 | Quantity | int64 | 0 | Số lượng |
| 21 | Discount | float64 | 0 | Tỷ lệ chiết khấu (0–0,85) |
| 22 | Profit | float64 | 0 | Lợi nhuận - biến mục tiêu |
| 23 | Shipping Cost | float64 | 0 | Chi phí vận chuyển |
| 24 | Order Priority | object | 0 | 4 mức: Critical, High, Medium, Low |

Đối chiếu với đề cương: đủ 17/17 cột yêu cầu. 
---

## 4. Vấn đề chất lượng dữ liệu

| Vấn đề | Mức độ | Xử lý |
|---|---|---|
| Định dạng ngày là `DD-MM-YYYY` | Nghiêm trọng | Bắt buộc dùng `format="%d-%m-%Y"` - xem cảnh báo bên dưới |
| `Postal Code` thiếu 80,51% | Nhẹ | Đã loại bỏ cột ở notebook 02 |
| `Order Date`, `Ship Date` đang là chuỗi | Nhẹ | Đã chuyển sang datetime ở notebook 02 |
| File dùng encoding `latin-1` | Nhẹ | Luôn đọc bằng `pd.read_csv(path, encoding="latin-1")` |
| `Order ID` / `Product ID` không duy nhất | Trung bình | 659 Order ID và 457 Product ID bị dùng lại - đếm đơn hàng phải dùng tổ hợp 3 cột |
| 23/24 cột không thiếu giá trị nào | - | Chất lượng dữ liệu rất tốt |

### CẢNH BÁO: bẫy định dạng ngày tháng

File ghi ngày theo dạng ngày-tháng-năm: `05-02-2013` nghĩa là ngày 5 tháng 2 năm 2013.

```python
# ĐÚNG
df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")

# SAI - lam sai 35,91% so dong ma KHONG bao loi
df["Order Date"] = pd.to_datetime(df["Order Date"], format="mixed")
```

| Cách đọc | Dòng bị sai ngày | Dòng giao hàng trước ngày đặt | Thời gian giao |
|---|---|---|---|
| Để tự đoán | 18.417 (35,91%) | 9.687 | −322 → 214 ngày (vô lý) |
| Chỉ định `%d-%m-%Y` | 0 | 0 | 0 → 7 ngày (hợp lý) |

---

## 5. Kết quả kiểm tra rủi ro rò rỉ dữ liệu

Đã đo trực tiếp trên dữ liệu thật:

| Chỉ số | Giá trị |
|---|---|
| Tương quan Pearson `Sales` ↔ `Profit` | 0,4849 (mức trung bình, không phải gần như tuyệt đối) |
| Profit Margin trung bình | 0,0474 (độ lệch chuẩn 0,4657 - biến động rất lớn) |
| R² khi có `Sales` trong đặc trưng | 0,6428 |
| R² khi không có `Sales` | 0,4654 |
| Chênh lệch | 0,1774 |

Kết luận sơ bộ (notebook 01): rò rỉ dữ liệu là có thật nhưng ở mức vừa phải.
`Profit` không suy ra được chỉ từ `Sales`, vì biên lợi nhuận còn phụ thuộc biên gốc của sản phẩm và chiết khấu.

> ### ĐÍNH CHÍNH (notebook 05) - không dùng con số 0,1774 trong báo cáo
>
> Phép đo ở trên thấp hơn thực tế. Nguyên nhân: tập đặc trưng "không có `Sales`" khi đó
> vẫn giữ `Shipping Cost`, mà `Shipping Cost` dự đoán được `Sales` với R² = 0,5899 -
> tức mang 59% thông tin của chính cột bị cấm. `Sales` vẫn lọt vào qua cửa sau nên chênh lệch
> đo được nhỏ hơn thực tế.
>
> | Biến mục tiêu | R² có `Sales` | R² không có `Sales` | Mức rò rỉ |
> |---|---|---|---|
> | `Profit` (tuyệt đối) | 0,6375 | 0,2535 | 0,3841 |
> | `Profit Margin` (tỷ lệ) | 0,8347 | 0,8008 | 0,0339 |
>
> Số liệu đúng để dùng: 0,3841. Đây cũng là căn cứ chọn `Profit Margin` làm biến mục tiêu
> (mức rò rỉ giảm hơn 11 lần). Chi tiết ở notebook 05.
>
> Bài học: khi kiểm tra rò rỉ phải loại cả cột thay thế gián tiếp, không chỉ cột nghi ngờ
> trực tiếp. Một cột tương quan mạnh với biến bị cấm cũng chính là rò rỉ.

Vẫn giữ nguyên nguyên tắc loại `Sales` khỏi đặc trưng và vẫn trình bày toàn bộ quá trình này trong báo cáo - cả phép đo sai
lẫn cách phát hiện ra nó - vì đó là một phần của phương pháp luận.

---

## 6. Ghi chú bắt buộc

- File trong thư mục này là CHỈ ĐỌC. Không sửa trực tiếp trong mọi trường hợp.
- Mọi biến đổi phải sinh file mới trong `data/interim/` hoặc `data/processed/`.
- Khi đọc file, bắt buộc dùng `encoding="latin-1"`, nếu dùng UTF-8 sẽ lỗi.
