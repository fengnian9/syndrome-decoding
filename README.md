# 伴随式译码实验

[阅读实验报告（PDF）](report/syndrome-decoding-report.pdf) · [LaTeX 源文件](report/syndrome-decoding-report.tex)

实验从 Prange 信息集译码出发，使用 Stern 型双列表搜索低重量误差向量。14 线程 C++ 实现的最高已验证码长为 380，OpenCL 实现的最高已验证码长为 450。

## 复核归档解

在仓库根目录运行以下命令。校验器只依赖 Python 3 标准库，会用原始校验矩阵检查伴随式和解重。

```sh
python code/sd.py verify code/search_results/SD_410_0 code/search_results/SD_410_0.sol
python code/sd.py verify code/search_results/SD_450_0 code/search_results/SD_450_0.sol
```

两档归档解的重量分别为 51 和 55。[结果清单](code/search_results/verified.csv)记录了各档命中运行的耗时，同目录的逐次日志可用于核对搜索轮数和限时未命中记录。编译 C++、运行 OpenCL 和复跑 Prange 的命令见报告的“环境与复现”。

## 编译报告

在 report 目录用 XeLaTeX 连续编译两次，以解析引用和图表编号。

```sh
xelatex -no-shell-escape syndrome-decoding-report.tex
xelatex -no-shell-escape syndrome-decoding-report.tex
```
