# confinv-lab

Mô phỏng đồ chơi của **Avoiding Repeated Optimization in Conformal
Inventory Planning** ([arXiv:2612.25839](https://arxiv.org/abs/2612.25839),
nộp 16/12/2026). Chọn khoảng conformal bất đối xứng cho tồn kho: ngân
sách lỗi `α` chia cho hai đuôi theo tỉ lệ `s` (đuôi trên `αs`, đuôi
dưới `α(1−s)`), mỗi đầu khoảng là một thống kê thứ tự của pool
calibration hữu hạn. Vì pool hữu hạn, nhiều giá trị `s` danh nghĩa
ánh xạ tới cùng residual rank, cùng đường khoảng và cùng đầu vào bộ
điều khiển tồn kho — tối ưu lại từng ứng viên là thừa. **Endpoint**
gom ứng viên sau khi dựng đường khoảng, **Rank-first** gom đường
residual-rank trước khi dựng endpoint đại diện; cả hai chỉ chia sẻ
rollout khi toàn bộ đầu vào bộ điều khiển trùng nhau và giữ nguyên
nhãn, vì điểm GIS (generalized interval score) có trọng số phụ thuộc
`s`. Tác giả báo trên M5 replay Endpoint giảm controller calls
390/774 xuống 42, speedup 2,55×/3,28×, Rank-first chậm hơn vì chi phí
gom đường; số liệu đó là của tác giả, repo này kiểm chứng cơ chế
bằng mô hình bảng chính xác.

## Mô hình

- **Context**: 3 series × 14 review, mỗi context có forecast, scale,
  hai pool residual định hướng cỡ `n` (mặc định 99) và nhu cầu thật.
  `s` và `α` là `Fraction` chính xác; rank theo đúng công thức bài
  báo `k_j = ⌈(n+1)(1−α_j)⌉`, ứng viên chỉ eligible khi cả hai rank
  tồn tại ở mọi context (rank-only).
- **Bộ điều khiển**: order-up-to minimax xác định
  `q* = (bU + hL)/(b+h)` với `h = 1, b = 9` (thiết lập Proposition 3
  của bài báo), roll qua các review, chi phí giữ hàng/thiếu hàng.
  Biến thể: capacity dùng chung giữa các series, bộ điều khiển ngẫu
  nhiên.
- **Chọn theo chi phí**: Naive (rollout mọi nhãn) vs Endpoint vs
  Rank-first, đếm controller calls / lần dựng endpoint / số nhóm
  rank–endpoint–action.
- **GIS**: `G_s = (U−L) + (L−y)₊/(α(1−s)) + (y−U)₊/(αs)`. Bản chứng
  nhận dùng cận dưới độ rộng (penalty ≥ 0), loại nhãn chỉ khi cận
  chứng minh tệ hơn hẳn incumbent, và tái dùng điểm chỉ khi có chứng
  nhận bằng nhau chính xác (cùng đường khoảng và cùng `s`, hoặc
  penalty bằng 0 cả hai phía). Baseline không an toàn: gộp nhãn theo
  endpoint, gom theo đơn hàng đầu tiên, loại bằng `≥`.

## Phát hiện chính (benchmark 16 bảng, ~34 giây)

- **Reuse là chính xác, và bão hoà theo lưới chứ không theo độ mịn.**
  Endpoint/Rank-first khớp Naive từng nhãn (chi phí, minimizer,
  winner) ở mọi cấu hình. Lưới `m = 50 → 1000` (41 → 801 nhãn
  eligible) controller calls đứng yên ở **17** trong khi Naive tăng
  tuyến tính — đúng hình dạng 390/774 → 42 của bài báo. Số nhóm
  quyết định bởi hình học rank: ô rank-pair rộng
  `Δs = 1/(α(n+1))`, nhãn nằm đúng trên breakpoint tạo nhóm
  singleton, còn lại mỗi nhóm chứa 39 nhãn ở lưới 400.
- **Pool nhỏ giết lưới trước khi reuse kịp giúp.** `n = 19, α = 0,1`:
  khoảng hỗ trợ Eq. (7) co thành một điểm `s = 0,5`, lưới 400 còn
  đúng 1 nhãn eligible. `n` tăng 49 → 999, số nhóm endpoint tăng
  7 → 197 (≈ `2αn`): pool càng lớn càng ít trùng lặp để khai thác,
  nên speedup của reuse là hàm của `αn` so với độ mịn lưới, không
  phải hằng số. Công thức rank attainable của bài báo
  `max{1, ⌈α(n+1)⌉−1}` khớp đếm trực tiếp ở mọi `(α, n)` đã quét;
  `α = 0,01` thì không nhãn nào eligible ở `n ≤ 99`.
- **Rank-first dựng ít endpoint hơn hẳn nhưng không miễn phí.**
  Rank-first dựng 17 đường endpoint thay vì 321, nhưng phải tính và
  hash rank path cho mọi nhãn. Mô hình đếm phép toán: Endpoint thắng
  khi chi phí dựng endpoint mỗi context ≤ ~1,2× chi phí tính rank
  chính xác, Rank-first chỉ thắng khi dựng endpoint đắt — khớp quan
  sát "Rank-first chậm hơn vì gom đường" của bài báo trong chế độ
  dựng rẻ.
- **Gộp nhãn GIS là sai, và chỉ cắn khi nhu cầu lệch.** Gộp nhãn theo
  endpoint giữ nhãn đầu nhóm: nhu cầu đối xứng thì winner không đổi
  0/40 seed, nhưng nhu cầu dịch lên `+0,35σ` đổi winner 16/40 seed,
  `+0,5σ` đổi 36/40 — trong cùng một nhóm endpoint, `s` lớn hơn có
  trọng số phạt đuôi trên nhỏ hơn nên GIS thấp hơn, đại diện đầu
  nhóm hệ thống hoá việc đánh giá quá cao. Đây là lý do bài báo giữ
  nhãn, và độ lệch nhu cầu quyết định mức độ nó quan trọng.
- **Chứng nhận GIS mạnh yếu theo tỉ trọng penalty.** Cận dưới độ
  rộng loại gần hết nhãn khi penalty nhỏ (lưới 801 nhãn chỉ 3 lần
  chấm đầy đủ), nhưng nhu cầu dịch `0,1/0,2/0,35/0,5` làm số lần
  chấm đầy đủ tăng 40 → 120 → 280 → 320/320: khi penalty áp đảo
  chênh lệch độ rộng, cận trở nên vô dụng và chứng nhận thoái hoá
  thành Naive cộng chi phí sắp xếp. Equality reuse chỉ thức dậy ở
  hoà penalty-0 (39 lần tái dùng, 1 lần chấm) và nhãn trùng `s`
  (2 lần) — đúng vị trí bài báo đặt nó. Loại bằng `≥` thay vì `>`
  nuốt mất minimizer hoà thật (2 → 1 trong ví dụ dựng tay hai khoảng
  khác nhau cùng độ rộng, cùng GIS).
- **Ba cách reuse không an toàn đều vỡ đo được.** Gom theo đơn hàng
  đầu tiên: tồn kho đầu `x0 = 90` chỉ còn 5 calls nhưng 240/321 nhãn
  sai chi phí (lệch tối đa 365) và winner đổi — đơn đầu bằng nhau
  không kéo theo trạng thái sau bằng nhau. Capacity dùng chung:
  tái dùng chi phí không-cap sai cả 161/161 nhãn khi capacity cắn,
  và winner dịch `s = 0,9 → 0,205` khi capacity siết 200 → 80 — giới
  hạn shared-capacity của bài báo. Bộ điều khiển ngẫu nhiên nhiễu
  5%: cùng đầu vào cho chi phí trải rộng 5,07%, tiền đề xác định là
  chịu lực.
- **Hấp thụ action cần tồn kho khổng lồ.** `K_act ≤ K_end ≤ K_grid`
  đúng, nhưng action path chỉ gộp (17 → 1) khi `x0 = 1000`, gấp
  ~20× mục tiêu order-up-to; `x0 = 400` vẫn 17 action phân biệt vì
  nhu cầu bào mòn tồn kho rồi các mục tiêu khác nhau lại tách ra.
  Residual ties thô (làm tròn 0,5) gộp 17 → 11 nhóm endpoint, cận
  dưới `L ≥ 0` với forecast nhỏ gộp 17 → 9 — hai cơ chế gộp
  rank→endpoint của bài báo đều tái lập.
- **Chọn theo chi phí và theo GIS là hai bài toán khác nhau.**
  Winner chi phí dao động `s = 0,305–0,605`, winner GIS
  `s = 0,2–0,695`, coverage thực tế 0,833–0,905 quanh danh nghĩa
  0,9 ở cả hai — reuse bảo toàn bài toán chọn đã tuyên bố, không
  tạo bảo đảm coverage, đúng phạm vi bài báo tự giới hạn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test
python3 benchmarks/bench_confinv.py     # 16 bảng, ~34 giây
```

Python ≥ 3.10, không phụ thuộc ngoài.

## English summary

Toy simulation of arXiv:2612.25839 (repeated-optimization avoidance
in conformal inventory planning). Exact rational tail allocations,
finite calibration pools, deterministic minimax order-up-to rollout.
Endpoint and Rank-first reuse match naive per-label evaluation
exactly while controller calls saturate at 17 as the grid grows
41 → 801 eligible labels; pool size caps the exploitable redundancy
at ~2αn distinct paths. Collapsing GIS labels by endpoint changes
the winner in 36/40 seeds once demand shifts +0.5σ; certified GIS
scoring degrades from 3 full evaluations to all 320 as penalty share
grows; first-order grouping, shared-capacity reuse and stochastic
control each break equivalence measurably.
