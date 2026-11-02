# Cây tổ hợp cấu hình (NHÁP, 2026-11-01 ~19:35, chờ người dùng duyệt trước khi vẽ)

Người dùng chọn **bản B bỏ các con là bản sao của cha** (~19:30): mỗi thế hệ thêm đúng một loại kỹ thuật, không vẽ lại
nút "không thêm gì". Mọi nút (kể cả nút trong) là một cấu hình.

- Gốc: full. Thế hệ 1: TQ 3-bit, TQ K3V4, TQ 4-bit (trái → phải). Thế hệ 2: + W4A8 FP8. Thế hệ 3: + top-k 6, + top-k 7.
  Thế hệ 4: + CacheBlend r 0, 0.16, 0.5, 0.8.
- **36 cấu hình** (3 + 3 + 6 + 24), không trùng nhau. Không có các tổ hợp bỏ qua một bước (vd. TQ 3-bit + top-k 7 không
  W4A8; TQ 4-bit + CacheBlend không top-k).
- Nhánh trái nhất: full → TQ 3-bit (#3) → #4 → **#6** → #10 (lá trái nhất là #10 vì không còn lá "(#6)"). #6 giờ chỉ
  xuất hiện một lần (thế hệ 3); #7–#10 là con của #6 ở thế hệ 4.
- "W4A8" = W4A8 FP8, "CB" = CacheBlend; `[#k]` = số cấu hình trong PLAN.md (#7–#10 đang đo, cấu hình không có số: chưa
  đo, chưa có trong kế hoạch). Sinh bằng script, không gõ tay.

```
full  [#0]
├── [thế hệ 1] TQ 3-bit  [#3]
│   └── [thế hệ 2] TQ 3-bit + W4A8 FP8  [#4]
│       ├── [thế hệ 3] TQ 3-bit + W4A8 FP8 + top-k 6  [#6]
│       │   ├── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 6 + CB r = 0  [#10]
│       │   ├── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 6 + CB r = 0.16  [#9]
│       │   ├── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 6 + CB r = 0.5  [#8]
│       │   └── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 6 + CB r = 0.8  [#7]
│       └── [thế hệ 3] TQ 3-bit + W4A8 FP8 + top-k 7  [#5]
│           ├── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 7 + CB r = 0
│           ├── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 7 + CB r = 0.16
│           ├── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 7 + CB r = 0.5
│           └── [thế hệ 4] TQ 3-bit + W4A8 FP8 + top-k 7 + CB r = 0.8
├── [thế hệ 1] TQ K3V4  [#2]
│   └── [thế hệ 2] TQ K3V4 + W4A8 FP8
│       ├── [thế hệ 3] TQ K3V4 + W4A8 FP8 + top-k 6
│       │   ├── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 6 + CB r = 0
│       │   ├── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 6 + CB r = 0.16
│       │   ├── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 6 + CB r = 0.5
│       │   └── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 6 + CB r = 0.8
│       └── [thế hệ 3] TQ K3V4 + W4A8 FP8 + top-k 7
│           ├── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 7 + CB r = 0
│           ├── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 7 + CB r = 0.16
│           ├── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 7 + CB r = 0.5
│           └── [thế hệ 4] TQ K3V4 + W4A8 FP8 + top-k 7 + CB r = 0.8
└── [thế hệ 1] TQ 4-bit  [#1]
    └── [thế hệ 2] TQ 4-bit + W4A8 FP8  [#1.1]
        ├── [thế hệ 3] TQ 4-bit + W4A8 FP8 + top-k 6
        │   ├── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 6 + CB r = 0
        │   ├── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 6 + CB r = 0.16
        │   ├── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 6 + CB r = 0.5
        │   └── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 6 + CB r = 0.8
        └── [thế hệ 3] TQ 4-bit + W4A8 FP8 + top-k 7  [#1.2]
            ├── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 7 + CB r = 0
            ├── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 7 + CB r = 0.16
            ├── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 7 + CB r = 0.5
            └── [thế hệ 4] TQ 4-bit + W4A8 FP8 + top-k 7 + CB r = 0.8
```
