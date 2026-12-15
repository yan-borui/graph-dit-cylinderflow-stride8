# Ellipse 反向噪声 TTS

在已有 Ellipse 推理环境中把 [tts_antithetic.py](tts_antithetic.py) 放到含 `graph_dit/` 和 `mesh_scores.py` 的代码根目录。脚本基于 `5b45eb9`，只读取现有权重和缓存。需要单机四卡。已做静态检查，四卡实测待完成。

## 完整 Validation100

将 ROOT 换成包含 ellipse 子目录的实验根目录。使用原训练代码环境与数据，输出指定新目录。

```bash
export ROOT=/data/dit_unified_vgae_20261212
torchrun --standalone --nproc-per-node=4 tts_antithetic.py \
  --root "$ROOT" --split validation --steps 6 --k 8 --space physical \
  --output "$ROOT/tts/ellipse-s6-k8-physical-validation"
```

输入为 `ellipse/data`、`ellipse/native/latents` 和 `ellipse/native/runs/diffusion/checkpoints/update_000250000.pt`。固定 seed 0、EMA 0.999、FP32、均匀 DDIM、eta 0、温度 1、64 帧、dt 0.15。沿用原网格全节点评分。只在生成两个预测之后读取参考场。

每条轨迹使用 seed_draw(index, 0..7) 生成八份初始噪声。独立组使用全部八份。配对组使用前四份及其逐元素相反数，不修改初始流场、网格、去噪过程或边界。共享前四个成员，共计算 12 个成员。每个 K8 估计量单独使用 48 次成员级去噪，批处理时实际调用数不同。联合运行时间不代表单组延迟。

- `--space physical` 先解码再平均物理场，作为主对照。`--space latent` 在反标准化后的潜空间平均，每组解码一次，另设输出目录。
- `--k` 可取 2、4、8、16。`--batch` 控制每次同时去噪的成员数量，默认 4。参数改变时另设目录。
- 原命令可以续算同一任务未完成的轨迹，已有结果保持原样。若出现失败，检查原记录并用新目录重跑。固定方案后将 split 改为 test 并更换输出目录，保留已有 Test 探索记录。

## 结果

`identity.json` 记录权重、数据和采样设置。`cases/` 记录逐轨迹种子、逐帧 UV、物理指标及失败原因。`summary.json` 包含两组的轨迹平均指标。先检查 failed 为零。uv_relative_rmse 是比例值，mean_gain_pp 是独立减配对的 UV 百分点，正数代表配对较好。95% 区间按轨迹配对重采样 10,000 次，仅反映当前种子下的轨迹差异。
