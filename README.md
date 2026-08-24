# CX/CC Multi-Pass Cell Simulator

用于 concave–convex（CC/CX）非实焦点 multi-pass cell 的本地科研网页工具。它覆盖进腔前平凸透镜–凸面镜缩束与模式匹配、Gaussian/ABCD 本征模、Herriott 离轴光线、镜面负载、空气 Kerr 相位、简化 SPM、TL 脉宽与几何扫描。

## 安装

```bash
python -m venv .venv
```

Windows：

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
```

Linux/macOS：

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## 运行

```bash
streamlit run app.py
```

测试：`pytest -q`。

## 定义

- ROC：凹面 CC 为正，凸面 CX 为负；镜反射矩阵为 `[[1,0],[-2/R,1]]`。
- RT：从 CC 反射后出发，经 CX 反射再回到 CC 反射后的一个完整往返。
- one-way segment：CC→CX 或 CX→CC 的单程；因此总单程数为 `2 × RT`。
- beam diameter：`1/e²` 强度直径 `2w`。
- B-integral：轴上 Kerr 非线性相移；本版的总 B 为各单程相同的简化线性累积。
- 进腔缩束：输入默认按 15 mm 准直 Gaussian 光束处理；平凸透镜 `f_L>0`，凸面镜等效焦距 `f_M<0`，反射光路使用展开坐标。理想线性缩束不改变峰值功率，页面按用户设置的总透过率扣除实际损耗。

## 模型限制

本工具是几何筛选和第一轮实验估算，不包含全衍射、Kerr lens 光束重塑、时空耦合、等离子体、完整 Raman/3D NLSE、镜面像差或真实镀膜谱相位。上传光谱缺少 FROG 谱相位时，SPM/TL 结果只表示趋势。
