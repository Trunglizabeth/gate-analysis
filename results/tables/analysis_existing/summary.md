# Phân tích log

## Học và tổng quát hóa (Việc 3)

| Khởi tạo | Nhóm | Task | n | Epoch chọn | Val loss min | Val tăng tới cuối | Val − train tại epoch chọn | Train loss min | Holdout tại epoch chọn ×100 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| orthogonal x1 | baseline | cola | 5 | 1.40 | 0.379 | 0.223 | -0.027 | 0.062 | 59.2940 |
| orthogonal x1 | baseline | mrpc | 5 | 2.20 | 0.403 | 0.259 | 0.036 | 0.060 | 84.7168 |
| orthogonal x1 | baseline | rte | 5 | 2.60 | 0.621 | 0.300 | 0.094 | 0.142 | 67.3646 |
| gaussian x32 | baseline | cola | 5 | 2 | 0.369 | 0.204 | 0.087 | 0.066 | 60.9687 |
| gaussian x32 | baseline | mrpc | 5 | 2.40 | 0.405 | 0.221 | 0.022 | 0.079 | 84.1098 |
| gaussian x32 | baseline | rte | 5 | 2.80 | 0.614 | 0.265 | 0.022 | 0.130 | 66.3538 |
| gaussian_unit_norm | baseline | cola | 5 | 1.40 | 0.389 | 0.462 | -0.018 | 0.012 | 60.0962 |
| gaussian_unit_norm | baseline | mrpc | 5 | 1.80 | 0.425 | 0.298 | -0.036 | 0.137 | 82.3834 |
| gaussian_unit_norm | baseline | rte | 5 | 3.20 | 0.661 | 0.529 | 0.013 | 0.155 | 60.2888 |
| gaussian x1 | baseline | cola | 5 | 1.40 | 0.373 | 0.295 | -0.037 | 0.058 | 60.1970 |
| gaussian x1 | baseline | mrpc | 5 | 3 | 0.400 | 0.283 | 0.156 | 0.058 | 85.6766 |
| gaussian x1 | baseline | rte | 5 | 2.40 | 0.633 | 0.229 | 0.038 | 0.207 | 64.4765 |
| orthogonal x32 | baseline | cola | 5 | 2 | 0.361 | 0.212 | 0.079 | 0.060 | 62.1271 |
| orthogonal x32 | baseline | mrpc | 5 | 2.20 | 0.414 | 0.235 | 0.039 | 0.066 | 84.0445 |
| orthogonal x32 | baseline | rte | 5 | 2.40 | 0.628 | 0.249 | 0.090 | 0.128 | 65.1986 |

## Router có học không (Việc 3)

| Khởi tạo | Nhóm | Task | Σ thay đổi W | max \|G\| cuối | ‖w‖ bật / tắt | ρ (trung vị) | mean k | k = 0 | Quyết định đổi so với epoch tham chiếu |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| orthogonal x1 | baseline | cola | 0.593 | 0.00131 | 0.941 / 0.642 | 0.029 | 4.870 | 0.000 | 0.038 |
| orthogonal x1 | baseline | mrpc | 0.466 | 0.00118 | 0.970 / 0.835 | 0.023 | 5.034 | 0.000 | 0.056 |
| orthogonal x1 | baseline | rte | 0.433 | 0.000981 | 0.977 / 0.885 | 0.021 | 5.152 | 0.000 | 0.047 |
| gaussian x32 | baseline | cola | 0.370 | 0.00122 | 31.635 / 31.593 | 0.00699 | 4.653 | 0.000 | 0.035 |
| gaussian x32 | baseline | mrpc | 0.360 | 0.00139 | 31.844 / 31.825 | 0.00494 | 4.614 | 0.000 | 0.038 |
| gaussian x32 | baseline | rte | 0.360 | 0.00105 | 31.887 / 31.873 | 0.00409 | 4.586 | 0.000 | 0.032 |
| gaussian_unit_norm | baseline | cola | 0.827 | – | – / – | – | – | – | – |
| gaussian_unit_norm | baseline | mrpc | 0.575 | – | – / – | – | – | – | – |
| gaussian_unit_norm | baseline | rte | 0.502 | – | – / – | – | – | – | – |
| gaussian x1 | baseline | cola | 0.596 | 0.00155 | 0.937 / 0.642 | 0.028 | 4.826 | 0.000 | 0.035 |
| gaussian x1 | baseline | mrpc | 0.474 | 0.00134 | 0.969 / 0.831 | 0.019 | 5.066 | 0.000 | 0.064 |
| gaussian x1 | baseline | rte | 0.438 | 0.000831 | 0.978 / 0.885 | 0.019 | 5.117 | 0.000 | 0.054 |
| orthogonal x32 | baseline | cola | 0.372 | 0.00146 | 31.637 / 31.593 | 0.00717 | 4.660 | 0.000 | 0.036 |
| orthogonal x32 | baseline | mrpc | 0.359 | 0.00119 | 31.846 / 31.825 | 0.00539 | 4.579 | 0.000 | 0.036 |
| orthogonal x32 | baseline | rte | 0.359 | 0.000959 | 31.895 / 31.880 | 0.00395 | 4.670 | 0.000 | 0.031 |

## Loss phụ (Việc 5)

| Khởi tạo | Nhóm | Task | aux·α / task (epoch 1) | L_div epoch 1 → cuối | L_simp cuối | ‖∇task‖ | ‖α∇L_div‖ | ‖α∇L_simp‖ | cos(task, div) | cos(task, simp) | Độ tách expert |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| orthogonal x1 | baseline | cola | 0.020 | 0.041 → 0.012 | 0.810 | – | – | – | – | – | – |
| orthogonal x1 | baseline | mrpc | 0.017 | 0.044 → 0.00622 | 0.911 | – | – | – | – | – | – |
| orthogonal x1 | baseline | rte | 0.014 | 0.040 → 0.00462 | 0.937 | – | – | – | – | – | – |
| gaussian x32 | baseline | cola | 0.654 | 0.267 → 0.259 | 31.617 | – | – | – | – | – | – |
| gaussian x32 | baseline | mrpc | 0.527 | 0.245 → 0.269 | 31.836 | – | – | – | – | – | – |
| gaussian x32 | baseline | rte | 0.448 | 0.238 → 0.262 | 31.881 | – | – | – | – | – | – |
| gaussian_unit_norm | baseline | cola | 0.021 | – → – | – | – | – | – | – | – | – |
| gaussian_unit_norm | baseline | mrpc | 0.018 | – → – | – | – | – | – | – | – | – |
| gaussian_unit_norm | baseline | rte | 0.016 | – → – | – | – | – | – | – | – | – |
| gaussian x1 | baseline | cola | 0.021 | 0.080 → 0.012 | 0.808 | – | – | – | – | – | – |
| gaussian x1 | baseline | mrpc | 0.018 | 0.141 → 0.00598 | 0.909 | – | – | – | – | – | – |
| gaussian x1 | baseline | rte | 0.016 | 0.161 → 0.0046 | 0.938 | – | – | – | – | – | – |
| orthogonal x32 | baseline | cola | 0.654 | 0.069 → 0.109 | 31.618 | – | – | – | – | – | – |
| orthogonal x32 | baseline | mrpc | 0.519 | 0.057 → 0.164 | 31.837 | – | – | – | – | – | – |
| orthogonal x32 | baseline | rte | 0.446 | 0.047 → 0.150 | 31.888 | – | – | – | – | – | – |

Ô "–": log của run đó chưa có đại lượng này (run cũ không ghi L_div, L_simp, gradient từng phần, độ tách expert và routing epoch 0). Với run cũ, L_simp lấy từ độ dài cột W cuối epoch và L_div ước lượng bằng aux/α − L_simp, trong đó aux là trung bình trên các bước train của epoch.
