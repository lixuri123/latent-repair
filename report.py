"""Regenerate the pilot's Chinese report from the checked paired results."""
from analyze import OUT,read

summary=read('summary.json')
assert summary['selected_end']==7
a,b=[summary['splits'][s] for s in ('test','shift')]
def ci(v):
    return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
def cell(x,k):
    m=x['methods'][k]
    return f"{m['correct']}/512 ({100*m['correct']/512:.2f}%)"
lines=['# Qwen3.5-2B-Base 两跳推理初验','',
'冻结模型，3,072 条合成题，人物 → 城市 → 代码。训练 1,536，开发 512，两个留出集各 512。每两条共享事实结构并交换两个城市的代码，同一对只进入一个集合。随机种子 20261218。使用四个候选 token 中得分最高者，随机水平 25%。','',
'同模板测试沿用 lives in、code 和所有格问法。迁移测试同时换人名、城市、关系、标签名和问法，无法单独归因于模板。第二跳单测直接给出正确城市。','',
'|方法|同模板|修对 / 改错|迁移|修对 / 改错|','|---|---:|---:|---:|---:|']
for k,name in [('hop1','单问城市'),('hop2','给定正确城市查代码'),('readout','第 7 层直接读城市'),('base','直接回答'),('loop7','只重算第 4–7 层'),('internal7','内部读城市后干预'),('internal_loop7','内部读城市后干预并重算'),('early3','另问城市后在第 3 层干预'),('pred7','另问城市后在第 7 层干预'),('pred_loop7','另问城市后干预并重算'),('noise_loop7','等幅随机扰动并重算'),('wrong_loop7','错误城市干预并重算'),('gold_loop7','正确城市干预并重算（诊断上限参考）'),('hidden','隐藏状态选择操作'),('confidence','置信度选择操作'),('explicit','显式两步，先问城市再查代码')]:
    def flips(d):
        m=d['methods'][k]
        return f"{m['repair']} / {m['damage']}" if 'repair' in m else '—'
    lines.append(f'|{name}|{cell(a,k)}|{flips(a)}|{cell(b,k)}|{flips(b)}|')
lines+=['','## 关键差值','',
'单位为百分点。方括号内为对 256 个题对进行 5,000 次配对 bootstrap 的 95% 区间，未校正多重比较。','',
'|差值|同模板|迁移|','|---|---:|---:|']
for key,title in [('internal_minus_loop_pp','内部读城市联合干预 − 仅循环'),('joint_minus_loop_pp','另问城市联合干预 − 仅循环'),('joint_minus_noise_loop_pp','另问城市联合干预 − 随机扰动循环'),('interaction_pp','另问城市条件的交互效应'),('hidden_minus_fixed_pp','隐藏状态选择 − 开发集最佳固定策略')]:
    lines.append(f'|{title}|{ci(a[key])}|{ci(b[key])}|')
for s,title in ((a,'同模板'),(b,'迁移')):
    p=s['probe']
    lines+=['',f'### {title}','',
            f"两次单跳都对 {s['both']} 题，其中组合回答错误 {s['composition_errors']} 题。限定为原模型、同层直接干预和单独循环均错，仅联合干预答对的题数，另问城市时为 {s['joint_only']}，内部读取时为 {s['internal_joint_only']}。这只说明在该组配置中出现差异。",'',
            f"隐藏状态 / 置信度的错误预测 AUROC 为 {p['hidden']['error_auc']} / {p['confidence']['error_auc']}。在原本错误的子集内，预测另问城市联合干预可修复性的 AUROC 为 {p['hidden']['joint_repair_auc_given_error']} / {p['confidence']['joint_repair_auc_given_error']}。"]
lines+=['','## 实验边界','',
'层号从 0 开始。开发集按额外询问城市的联合策略准确率在 4–7、8–11、12–15 中选择了 4–7。固定该窗口后补做内部读出与更早干预对照。内部读取用第 7 层倒数第二个 token 经末层归一化和词表投影后，在四个城市中取最大值。','',
'干预在倒数第二个 token 混入所选城市首次出现处的同层状态，先匹配范数，混合比例 0.5。循环对全序列额外执行四层，位置不变，不复用缓存，原状态与重算状态各占一半。随机对照匹配正确城市干预的位移范数。','',
'隐藏状态选择器用第 7 层末 token 的岭回归，预测原样、干预、重算、联合四种操作相对直接回答的收益。干预分支需额外单问城市。置信度基线使用原始完整输出。未匹配 FLOPs，不能据此宣称加速。仅覆盖一种模型、两种合成问法，不能外推到通用 Agent。','',
'逐题记录见 [predictions.csv](predictions.csv)，完整统计见 [summary.json](summary.json)。']
(OUT/'结果.md').write_text('\n'.join(lines)+'\n')
