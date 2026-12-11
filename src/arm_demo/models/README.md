# Model phân loại do người dùng cung cấp

`best.pt` được sao chép nguyên vẹn từ
`3dof_ai/runs/runs/detect/train/weights/best.pt`, không train lại.
Checkpoint ghi Ultralytics 8.4.175, kiến trúc YOLO26n, ảnh train 640.

SHA-256: `80f1cb51f5c654d820186e79286e7c9ef9e4a6500125f66f995fa786b740d55b`.

Ánh xạ theo tên trong checkpoint và `data.yaml`, không theo thứ tự tùy ý:

| ID | Nhãn đã train | Tên dùng trong Gazebo |
| -- | -- | -- |
| 0 | gear | gearsd2 |
| 1 | nutcropper | nutbonze |
| 2 | nutsteel | nutsteel |

Ba STL trong `meshes/products/` cũng được sao chép nguyên vẹn từ `3dof_ai`.
Chỉ mang checkpoint tốt nhất và mesh cần chạy sang workspace chính;
không cần copy dataset, `last.pt`, ảnh biểu đồ hoặc zip vào package.
Asset do người dùng cung cấp không tự động được cấp lại giấy phép theo
license của phần robot. Dataset gốc ghi `Private`.
