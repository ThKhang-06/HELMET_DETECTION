# HELMET//VISION – giai đoạn 1
Python 3.10+; mở thư mục này trong VS Code. PowerShell:

```
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Mở http://127.0.0.1:8000 ; Swagger: http://127.0.0.1:8000/docs.
Đặt yolo26s.pt cạnh main.py nếu đã có; nếu không Ultralytics sẽ thử tải khi inference lần đầu (cần mạng). PyTorch CPU/GPU tùy môi trường; không đảm bảo CUDA tự cài.
API POST /detect multipart field `file`, tùy chọn conf_nguoi, conf_xe, nguong_ngang, nguong_doc. GET /config và /health. Health chỉ xác nhận API sống, model_loaded cho biết đã nạp mô hình.
Giao diện local được kèm để thử ngay, không cần AI Studio. Nếu dùng frontend AI Studio, đặt URL backend và CORS_ORIGINS đúng origin của frontend; preview cloud không mặc nhiên truy cập localhost. Không có phân loại mũ ở phiên bản này.
Thuật toán giữ thứ tự detection, mỗi người lấy xe hợp lệ đầu tiên, không giới hạn nhiều người trên một xe. ID cục bộ, không tracking. Thời gian xử lý bao gồm chờ khóa, tải model lần đầu, inference và ghép; không phải chỉ latency YOLO.
