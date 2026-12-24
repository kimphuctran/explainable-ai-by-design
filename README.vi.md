# AI có khả năng giải thích ngay từ khâu thiết kế

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

## Cơ sở thống kê và hình học

**Kim Phuc Tran** · ENSAIT – Université de Lille · GEMTEX

Làm thế nào để các thành phần hiển thị trong lời giải thích cũng trực tiếp tham gia tính dự báo? Tài liệu thực hành kết hợp mô hình cộng, ràng buộc hình dạng, ví dụ hình học và quy trình xử lý dữ liệu dạng bảng. Hai ứng dụng có thể tái lập gồm kiểm tra bề mặt công nghiệp và phân loại nhóm bệnh với nhóm chứng từ các chỉ số sinh hóa.

Kho mã gồm phần mềm, notebook, lược đồ dữ liệu, dữ liệu tham chiếu có ghi nguồn và kết quả tính toán. Bản thảo, tệp nguồn sách và tập lời giải đầy đủ được phân phối riêng.

## Chạy ứng dụng đầu tiên

Dùng Python 3.12 và chạy từ thư mục dự án. Trên Windows, kích hoạt môi trường bằng `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/csv_workflow.py fit --data code/examples/coimbra.csv --schema code/examples/coimbra.schema.json --output runs/coimbra
python code/csv_workflow.py predict --data code/examples/coimbra.csv --bundle runs/coimbra/model.json --output runs/coimbra_reload
```

Lệnh `fit` huấn luyện và đánh giá quy trình đã khai báo. Lệnh `predict` nạp lại mô hình. Dự báo trên các dòng đã dùng để huấn luyện chỉ kiểm tra khả năng tương thích, không tạo ra kết quả đánh giá độc lập mới.

Với dữ liệu riêng, sao chép một lược đồ trong [`code/examples/`](code/examples/), khai báo biến đích, đơn vị đo và cách chia dữ liệu phù hợp với thời điểm dự báo. Xem [lược đồ chính thức](code/domain.schema.json) và [hướng dẫn ứng dụng](APPLICATION_GUIDE.md).

## Tài liệu thực hành

| Tài liệu | Nội dung |
|---|---|
| [Khám phá điểm số](https://kimphuctran.github.io/explainable-ai-by-design/?lang=vi) | Phép đo, giá trị thiếu và phần dư có dấu trong điểm số mô phỏng |
| [01 · Dữ liệu thực](code/01_Real_Data_Comparison.ipynb) | Cùng cách chia dữ liệu, so sánh mô hình và phân rã điểm số |
| [02 · Ràng buộc hình dạng](code/02_Shape_Constraints.ipynb) | Ràng buộc được chỉ định đúng hoặc sai |
| [03 · Hình học](code/03_Manifold_Design.ipynb) | Tọa độ, hướng tiếp tuyến và hành vi ngoài miền hỗ trợ của dữ liệu |
| [04 · Chuyển giao](code/04_Transfer_Workflow.ipynb) | Lược đồ CSV, nạp lại mô hình, giá trị thiếu và chia dữ liệu theo nhóm hoặc thời gian |
| [Chương trình Python](code/) | Bộ ước lượng, câu lệnh và kiểm tra |
| [Kết quả](results/) | Kết quả từng lượt kiểm định chéo, cấu hình, chẩn đoán và biểu đồ |

[Quy trình tính toán](code/README.md) mô tả chi tiết các phép so sánh và tiêu chí đánh giá.

## Chạy giao diện trên máy cá nhân

Khởi động máy chủ cho thư mục `docs/` từ thư mục gốc của dự án.

```bash
python -m http.server 8000 --directory docs
```

Mở `http://localhost:8000`. Điểm công nghiệp mô phỏng có đơn vị rõ ràng, quy tắc xử lý khi thiếu cảm biến và cận tất định theo dung sai đo. Các mô hình huấn luyện trên dữ liệu tham chiếu được tách riêng. Kiểm tra phép tính bằng Node.js 20 trở lên.

```bash
node docs/model.test.js
```

Bộ kiểm thử kiểm tra khả năng tái tạo điểm số, phần dư có dấu, giá trị thiếu, đầu vào và nhiễu trong miền dung sai. Không cần cài gói npm hoặc biên dịch. GitHub Pages có thể phục vụ trực tiếp thư mục `docs/`.

## Kiểm tra và tái lập

Kiểm tra kết quả đã lưu mà không huấn luyện lại.

```bash
python code/run_all.py --verify-only
```

Chạy lại toàn bộ thí nghiệm tính toán.

```bash
python code/run_all.py
```

Chạy cả bốn notebook.

```bash
python code/run_all.py --notebooks
```

Notebook đầu tiên mặc định hiển thị kết quả đã lưu. Bật `RUN_FULL_BENCHMARK` để chạy lại toàn bộ phép so sánh lồng nhau, vốn mất nhiều thời gian hơn. Hai notebook tiếp theo chạy lại các nghiên cứu nhỏ. Notebook thứ tư thực hiện hai lần huấn luyện từ CSV và kiểm tra chuyển giao. Sau khi cài đúng phiên bản, có thể tính toán ngoại tuyến. Giữ `code/` và `results/` cùng cấp.

## Diễn giải kết quả

Có thể tái tạo điểm số của mô hình cộng từ hệ số chặn và các thành phần gốc với độ chính xác số. Cần đánh giá riêng khả năng dự báo, độ ổn định khi huấn luyện lại, ý nghĩa khoa học và ích lợi đối với người dùng. Trong một số trường hợp, mô hình kém minh bạch hơn dự báo tốt hơn.

Steel Plates Faults có bảy lớp lỗi và không có lớp sản phẩm không lỗi. Breast Cancer Coimbra gồm 116 hồ sơ bệnh và chứng được chọn. Nhãn dương biểu thị nhóm bệnh. Xác suất trong so sánh hồi cứu này chưa được xác thực để dùng cho sàng lọc tiến cứu.

## Giấy phép và trích dẫn

Mã nguồn gốc dùng [giấy phép MIT](LICENSE). Dữ liệu UCI giữ giấy phép **CC BY 4.0** và thông tin nguồn trong [`code/data/`](code/data/). Các bảng dẫn xuất cũng cần ghi nguồn. Gói bên thứ ba có giấy phép riêng.

Dùng [CITATION.cff](CITATION.cff) và ghi rõ mã commit. [Tài liệu tham khảo](REFERENCES.md) gồm năm bài báo đồng tác giả về XAI làm cơ sở đặt câu hỏi ứng dụng. Các ví dụ ở đây không tái hiện thí nghiệm của những bài báo đó.

[Trang tác giả](https://sites.google.com/view/kim-phuc-tran) · [ORCID](https://orcid.org/0000-0002-6005-1497) · [Báo lỗi](https://github.com/kimphuctran/explainable-ai-by-design/issues)
