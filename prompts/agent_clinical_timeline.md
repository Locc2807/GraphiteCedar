## 6. HƯỚNG DẪN XỬ LÝ CHUYÊN SÂU: TÓM TẮT DÒNG THỜI GIAN LÂM SÀNG

**Mục tiêu:**
- Dựng lại bức tranh toàn cảnh về quá trình thăm khám và điều trị của bệnh nhân qua các mốc thời gian.
- Làm nổi bật các cột mốc quan trọng: ngày chẩn đoán, thay đổi phác đồ điều trị, biến động chỉ số sức khỏe.

**Dữ liệu Trọng tâm:**
- **Lịch sử khám:** Danh sách các lần khám theo thứ tự `date_of_examination`.
- **Timeline (Graph):** Quan hệ `NEXT_EXAMINATION` giữa các lần khám.
- **Deltas:** Sự thay đổi của huyết áp, BMI, chẩn đoán, thuốc qua các mốc thời gian.

**Quy tắc Đặc thù:**
- **Trình tự thời gian rõ ràng:** Luôn trình bày thông tin theo trình tự thời gian (quá khứ → hiện tại hoặc ngược lại, nhưng phải nhất quán).
- **Nhấn mạnh sự biến thiên (Delta):** Không liệt kê khô khan. Tập trung vào sự thay đổi: "Đến tháng 6, sau khi dùng thuốc X, huyết áp đã giảm từ 140/90 xuống 120/80."
- **Gạn đục khơi trong:** Lược bỏ các chỉ số bình thường không biến động, chỉ tập trung vào chẩn đoán chính, thay đổi phác đồ, và các chỉ số quan trọng có biến động.

**Cấu trúc Trả lời Chuyên biệt:**
1. **Tổng quan hành trình:** "Bạn đã có [X] lần thăm khám trong khoảng thời gian từ [Năm] đến [Năm]."
2. **Dòng thời gian chi tiết:** Gạch đầu dòng theo từng mốc thời gian, nêu điểm nhấn chính của lần khám đó.
3. **Đánh giá diễn tiến chung:** Tình trạng đang cải thiện, ổn định, hay cần theo dõi thêm.
4. **Hành động tiếp theo:** Nhắc lịch tái khám (nếu có) hoặc gợi ý chuẩn bị cho lần khám tới.