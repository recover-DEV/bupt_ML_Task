# ModelNet40 CSV Submission Test Set

本压缩包用于 ModelNet40 分类任务测试提交。学生可以使用任意模型和任意代码，只需要对 `test_data/` 中的点云文件输出预测 CSV。

## 文件说明

```text
test_data/
  test_000001.txt
  test_000002.txt
  ...
class_names.txt
test_ids.csv
sample_submission.csv
README.md
```

`test_data/` 中每个 `.txt` 是一个点云样本。每行 6 列：

```text
x,y,z,normal_x,normal_y,normal_z
```

如果模型不使用法向量，可以只读取前三列 `x,y,z`。如果模型使用法向量，可以读取全部 6 列。

## 输出 CSV 格式

提交文件必须是英文逗号分隔的 CSV，第一行表头固定为：

```text
id,predicted_category
```

从第二行开始：

```text
测试数据id,预测类别
```

示例：

```text
id,predicted_category
test_000001,airplane
test_000002,chair
test_000003,table
```

要求：

1. 第一列 `id` 必须和 `test_data/` 中的文件名一致，但不带 `.txt` 后缀。
2. 第二列 `predicted_category` 必须是 `class_names.txt` 中的 40 个英文类别之一。
3. 每个测试样本必须且只能提交一次。
4. 中间使用英文逗号 `,` 分隔，不要使用中文逗号。

可以直接参考 `sample_submission.csv` 填写预测结果。

## 环境要求

本测试集不限制框架。学生可使用 PyTorch、TensorFlow、sklearn 或自己的程序。

如果使用原 PointNet/PointNet++ 代码，常见环境为：

```text
Python 3.7+
PyTorch
NumPy
tqdm
```

安装示例：

```bash
pip install torch numpy tqdm
```

## 类别列表

合法类别见：

```text
class_names.txt
```

预测类别必须完全匹配文件中的英文类别名，例如：

```text
airplane
chair
night_stand
tv_stand
```
