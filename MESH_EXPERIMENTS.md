# 三组变网格实验

Airfoil 回答同一条流场轨迹换网格后，六种预测方法各损失多少精度，以及扩散相对确定性 Transformer 的收益如何变化。CylinderFlow 先用同一个 DiT 比较两份冻结 VGAE，把重建误差从 2.66% 降至 2.15% 的变化与下游预测对上。最后在 CylinderFlow 和 Ellipse 各固定一份 VGAE，用四组动力学实验分辨二维空间 RoPE 的作用。

| 可开始的工作 | 先完成的依赖 | 独立任务 |
| --- | --- | --- |
| Airfoil | 准备各网格的 Train/Validation 数据 | 两个网格的 VGAE 和四个外部基线可以并行。每个网格的两个 Transformer 等本版本 VGAE 导出 |
| CylinderFlow 换 VGAE | original epoch 1180、plain epoch 1740 两个导出 | 两个 DiT 可以并行 |
| 动力学 RoPE | CylinderFlow 根据上一组结果选定同一份表示；Ellipse 使用自己的 VGAE | 每个数据集内扩散／确定性与 RoPE 开／关独立。CylinderFlow 已完成的同表示扩散关组直接复用 |

## 1. 获取代码和设置共享目录

以下命令在 Linux 集群的 Bash 中运行。激活对应仓库已有的训练环境。将共享目录和权重变量换成实际绝对路径。每个训练作业申请同一节点四张 GPU，保留调度器分配的四卡可见列表。并行任务使用不同的 GPU 配额。

```bash
export CODE=/shared/mesh-code
export EXPERIMENT_ROOT=/shared/mesh-experiments
export RAW_ROOT="$EXPERIMENT_ROOT/raw"
mkdir -p "$CODE" "$EXPERIMENT_ROOT"
cd "$CODE"
owner=https://github.com/yan-borui
git clone -b feature/airfoil-remesh "$owner/graph-dit-cylinderflow-stride8.git" air-dit
git clone -b feature/airfoil-remesh "$owner/vgae-cylinderflow-stride8.git" air-vgae
git clone -b feature/airfoil-remesh "$owner/meshgraphnets-cylinderflow-stride8.git" mgn
git clone -b feature/airfoil-remesh "$owner/eagle-cylinderflow-stride8.git" eagle
git clone -b feature/airfoil-remesh "$owner/aroma-cylinderflow-stride8.git" aroma
git clone -b feature/airfoil-remesh "$owner/text2pde-multigeometry-1plus64.git" text2pde
git clone -b feature/cylinderflow-spatial-rope "$owner/graph-dit-cylinderflow-stride8.git" cf-dit
git clone -b feature/ellipse-spatial-rope "$owner/graph-dit-cylinderflow-stride8.git" ellipse-dit
```

在各训练作业中设置相同的 `CODE`、`EXPERIMENT_ROOT`、`RAW_ROOT`。`PYTHON` 可指向当前方法环境的 Python。以下 Bash 函数可复制到作业脚本中。

```bash
# 如果各方法装在不同环境，可以填写相应解释器，例如 METHOD_PY[mgn]=/shared/envs/mgn/bin/python。
declare -A METHOD_PY=()
air() { (cd "$CODE/$1" && PYTHON="${METHOD_PY[$1]:-${PYTHON:-python}}" bash scripts/airfoil_mesh.sh "$2" "$3"); }
dyn() { (cd "$CODE/$1" && bash scripts/dynamics_mesh.sh "$2"); }
compare() { (cd "$CODE/cf-dit" && "${PYTHON:-python}" -m graph_dit.mesh_compare "$@" --root "$EXPERIMENT_ROOT"); }
```

## 2. Airfoil 两种网格、六种方法

转换器按官方 Train1000、Validation100、Test100 的原始轨迹编号配对。每条轨迹固定一次网格，帧 0、8、…、512 的 UVP 共用该网格，存储间隔为 0.0016。`remesh` 锁定所有带边界标签的点及边界边端点，按相邻三角形高度移动内点，在凸四边形内翻转合法内部边。节点数、翼面、外边界和标签保持一致。前向和逆向映射用实际流体三角形的重心坐标，对共同位置的物理量计分。每个网格用自己的 65 帧 Train 数据拟合归一化；VGAE、潜变量统计及各基线缓存随网格隔离。

```bash
# 每个方法环境复用同一个文件系统。原始 meta.json、train.tfrecord、valid.tfrecord、test.tfrecord 放在 $RAW_ROOT/airfoil。
# 已有完整原始文件时可设置 export AIRFOIL_OFFLINE=1；默认自动获取缺少的文件。
for mesh in fixed remesh; do air air-vgae "$mesh" data; done

# 在 VGAE 环境。训练完成后自动导出 Validation 选定的权重。
for mesh in fixed remesh; do air air-vgae "$mesh" train; done

# 在各基线自己的环境分别执行对应方法；启动时会准备其训练数据和方法缓存。
for mesh in fixed remesh; do
  for method in mgn eagle aroma text2pde; do
    air "$method" "$mesh" train
  done
done

# 在 DiT 环境。两种动力学从各自网格的相同导出和缓存启动。
for mesh in fixed remesh; do
  for model in diffusion deterministic; do
    MODEL=$model air air-dit "$mesh" prepare
    MODEL=$model air air-dit "$mesh" train
  done
done
```

每版的 VGAE 导出在 `$EXPERIMENT_ROOT/airfoil/<mesh>/runs/vgae/campaign/runs/w512_d4-4-2_c4_seed0/dit_autoencoder.pt`。DiT 默认使用此文件。已有同版本导出时，可在 DiT 作业中设置 `AUTOENCODER`。训练中断后保持共享根目录、网格和方法相同，把 `train` 换为 `resume`。例如 `MODEL=deterministic air air-dit remesh resume`、`air aroma fixed resume`。

```bash
for mesh in fixed remesh; do
  for split in validation test; do
    for model in diffusion deterministic; do MODEL=$model air air-dit "$mesh" "$split"; done
    for method in mgn eagle aroma text2pde; do air "$method" "$mesh" "$split"; done
  done
done
for split in validation test; do
  compare airfoil --dataset airfoil --split "$split" --output "$EXPERIMENT_ROOT/tables/airfoil/$split"
done
```

基线调用各自的原生评测器和所选权重。MGN、EAGLE 各做一次预测。AROMA、Text2PDE 按各自采样器的三个标签分别计分，Text2PDE 沿用 DDIM20。扩散主对照为 S6、三个独立 K1；确定性模型预测一次。所有方法都在原网格、未来 64 帧上报告面积加权 UV 相对 RMSE，每条轨迹等权。往返误差使用原网格真值经过正向和逆向插值后的 UV，与预测误差采用相同的分母和权重。

## 3. CylinderFlow 的 plain 与 original VGAE

准备两个已有的 `dit_autoencoder.pt`。入口核对表示 ID、导出所记选优 epoch、粗层注意力结构及物理归一化；缓存、训练监控和最终解码共用同一个冻结编解码器。官方存储文件有 75 帧，每份 VGAE 使用其导出中的物理归一化，DiT 潜变量统计和训练缓存只使用 Train1000 的存储帧 0–64，预测 1–64，存储间隔为 0.08。

```bash
export CF_ORIGINAL_AE=/shared/weights/original/dit_autoencoder.pt
export CF_PLAIN_AE=/shared/weights/plain/dit_autoencoder.pt
cf() {
  local rep=$1 action=$2 ae
  case "$rep" in original) ae=$CF_ORIGINAL_AE ;; plain) ae=$CF_PLAIN_AE ;; *) return 2 ;; esac
  AUTOENCODER="$ae" REPRESENTATION="$rep" dyn cf-dit "$action"
}

for rep in original plain; do
  MODEL=diffusion ROPE=off cf "$rep" prepare
  MODEL=diffusion ROPE=off cf "$rep" train
  for split in validation test; do MODEL=diffusion ROPE=off cf "$rep" "$split"; done
done
for split in validation test; do
  compare vgae --dataset cylinderflow --split "$split" --output "$EXPERIMENT_ROOT/tables/vgae/$split"
done
```

恢复例子为 `MODEL=diffusion ROPE=off cf plain resume`。两个分支均固定原版 H1 DiT、seed 0，每卡一条轨迹、无额外累积，全局 batch 4，250k 更新共 100 万个训练窗口。原表示如果有历史 250k 训练目录和对应缓存，可以只在评测命令设置 `REUSE_RUN=/shared/history/run REUSE_ARTIFACTS=/shared/history/latents MODEL=diffusion ROPE=off cf original validation`，再按同样方式跑 `test`。入口检查数据与缓存、表示、完整训练配方、累计窗口、250k checkpoint 及 EMA 权重，并用本轮协议重新评分。若旧缓存覆盖 75 帧或其他设置不匹配，使用上面的 `original` 新训练入口。需要从已完成 plain 训练目录重新导出时，在其生产分支设置 `POSITION_ROOT` 后运行 `bash scripts/train_position.sh plain --export`。[VGAE 导出说明](https://github.com/yan-borui/vgae-cylinderflow-stride8/blob/feature/cylinderflow-vgae-rope-4gpu/POSITION.md)

## 4. 两个数据集的动力学 RoPE

根据上一组预测结果填写 `CF_SELECTED`。同一数据集的四组固定同一份冻结表示、潜变量缓存和训练配方。RoPE 开组在各注意力头把粗网格物理坐标分给 x、y 两轴，对 Q、K 的通道对做旋转。每个轴的 16 个波长按对数间距取值，下限是 Train 轨迹粗边中位长度的中位数乘 4，上限是 Train 轨迹最大轴向跨度的中位数。标定文件保存在 `latents/spatial_wavelengths.json`。原时间编码和 H1 邻域继续使用。

Ellipse 使用 MegaFlow2D 的独立划分 Train782／Validation100／Test100，保留原始案例号，帧 0 预测 1–64，存储间隔 0.15。已有 Ellipse VGAE 时直接填写 `ELLIPSE_AE`。需要训练该表示时，在 VGAE 环境执行下列命令，数据准备目录与后面的动力学入口共用。

```bash
git clone -b feature/megaflow2d-ellipse-uvp-4gpu https://github.com/yan-borui/vgae-cylinderflow-stride8.git "$CODE/ellipse-vgae"
(cd "$CODE/ellipse-vgae" && RAW_DATA_DIR="$RAW_ROOT/ellipse" DATA_DIR="$EXPERIMENT_ROOT/ellipse/data" \
  RESULT_ROOT="$EXPERIMENT_ROOT/ellipse/native/runs/vgae" bash scripts/ellipse_4gpu.sh train)
export ELLIPSE_AE="$EXPERIMENT_ROOT/ellipse/native/runs/vgae/campaign/runs/w512_d4-4-2_c4_seed0/dit_autoencoder.pt"
```

```bash
: "${CF_SELECTED:?根据第二组预测结果，先将 CF_SELECTED 设置为 original 或 plain}"
: "${ELLIPSE_AE:?填写 Ellipse 自己的 dit_autoencoder.pt 绝对路径}"
ell() { AUTOENCODER="$ELLIPSE_AE" dyn ellipse-dit "$1"; }

# CylinderFlow 的 diffusion/off 已在上一组训练并评测，继续其余三组。
for model in diffusion deterministic; do
  for rope in off on; do
    if [[ "$model/$rope" == diffusion/off ]]; then continue; fi
    MODEL=$model ROPE=$rope cf "$CF_SELECTED" train
    for split in validation test; do MODEL=$model ROPE=$rope cf "$CF_SELECTED" "$split"; done
  done
done
for model in diffusion deterministic; do
  for rope in off on; do
    MODEL=$model ROPE=$rope ell train
    for split in validation test; do MODEL=$model ROPE=$rope ell "$split"; done
  done
done

for split in validation test; do
  compare rope --dataset cylinderflow --representation "$CF_SELECTED" --split "$split" \
    --output "$EXPERIMENT_ROOT/tables/cylinderflow-rope/$CF_SELECTED/$split"
  compare rope --dataset ellipse --split "$split" --output "$EXPERIMENT_ROOT/tables/ellipse-rope/$split"
  ENSEMBLE=8 MODEL=diffusion ROPE=on cf "$CF_SELECTED" "$split"
  ENSEMBLE=8 MODEL=diffusion ROPE=on ell "$split"
done
```

主表固定 250k、EMA 0.999，EMA 沿用窗口计数约定。每个 split 包含全部 100 条轨迹。对三个 K1，各自解码并打分后在同轨迹内取均值。完整模型的 S6/K8 是先平均 8 个解码出的物理场，再打一次分。默认完整模型取 RoPE 开组；可用 `ROPE=off` 生成关组 K8，并在汇总时传 `--full-rope off`。[匹配 K1 协议](https://github.com/yan-borui/graph-dit-cylinderflow-stride8/blob/cad1b92ac071ea51006e2f34ea73897c7bb1d74e/MATCHED_K1.md)

## 5. 与外部基线比较、读取结果

CylinderFlow 和 Ellipse 的 K8 表使用各自同一 split、同一 1+64 任务的四份原生逐轨迹记录。每个数据集和 split 各准备一个 JSON 清单，记录真实权重、采样标签、采样方式及指标文件。`records` 接受逐行 JSON 或行数组 JSON，相对路径从清单所在目录解析。三种图基线可用原生 `case_metrics.jsonl`，Text2PDE 可用所选候选的 `case_metrics_journal.jsonl`。记录包含原轨迹号 `trajectory_index`、`seed` 或 `evaluation_seed`、`finite`、`uv_relative_rmse` 和 `per_frame_uv_relative_rmse`。下面的路径与权重名称需要换成各方法实际产物。

```json
[
  {"dataset":"ellipse","split":"test","method":"mgn","forecast_frames":[1,64],"labels":[0],"sampling":"one native rollout","checkpoint":"mgn/main/best.pt","records":"mgn/test/case_metrics.jsonl"},
  {"dataset":"ellipse","split":"test","method":"eagle","forecast_frames":[1,64],"labels":[0],"sampling":"one native rollout","checkpoint":"eagle/main/best.pt","records":"eagle/test/case_metrics.jsonl"},
  {"dataset":"ellipse","split":"test","method":"aroma","forecast_frames":[1,64],"labels":[0,1,2],"sampling":"native K1, three scores","checkpoint":"aroma/dynamics/best.pt","records":"aroma/test/case_metrics.jsonl"},
  {"dataset":"ellipse","split":"test","method":"text2pde","forecast_frames":[1,64],"labels":[0,1,2],"sampling":"DDIM20/K1","checkpoint":"text2pde/selected.ckpt","records":"text2pde/candidate_000/case_metrics_journal.jsonl"}
]
```

```bash
for split in validation test; do
  compare full --dataset cylinderflow --representation "$CF_SELECTED" --split "$split" \
    --external "$EXPERIMENT_ROOT/external/cylinderflow/$split.json" \
    --output "$EXPERIMENT_ROOT/tables/cylinderflow-full/$CF_SELECTED/$split"
  compare full --dataset ellipse --split "$split" --external "$EXPERIMENT_ROOT/external/ellipse/$split.json" \
    --output "$EXPERIMENT_ROOT/tables/ellipse-full/$split"
done
```

每个表目录保留 `inputs.json`、`summary.csv`、`paired_trajectories.csv`、`frame_curves.csv`。汇总先检查轨迹号、采样标签、表示及完整性。缺少轨迹会报错，含失败样本的比较保留失败计数，完整总体均值留空。误差使用百分数，差值 `delta_pp` 使用百分点，方向是右列减左列。

- **Airfoil** 的前六行按 `remesh − fixed` 的误差增幅降序排列；`left_roundtrip_percent`、`right_roundtrip_percent` 单列真值往返误差。`change_in_diffusion_gain` 是两种网格上“确定性误差减扩散误差”的变化，正值表示扩散收益扩大。
- **CylinderFlow 换 VGAE** 的 `plain_minus_original` 为负表示预测误差降低。`frame_curves.csv` 给出改善集中在哪些预测帧。
- **动力学 RoPE** 的 `rope_minus_off` 分别给出扩散和确定性模型的变化。完整模型表另列 S6/K8 与四个外部基线，保留原生采样方式及权重来源。
