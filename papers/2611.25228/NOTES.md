---
aliases:
  - "MKA: Evaluating Multimodal Knowledge Agents on end-to-end professional tasks"
  - "MKA"
---
# MKA: Evaluating Multimodal Knowledge Agents on end-to-end professional tasks

> 我们介绍多模态知识智能体（MKA）基准测试，它衡量自治代理执行依赖于视觉理解的端到端专业知识工作的程度。每个任务都需要一个智能体来提取和组合多个视觉密集文件中的信息，例如CAD蓝图、电子原理图、射线照片、复杂图表和地理空间地图，并以. xlsx、.pptx、.pdf、.docx、.html或.png格式生成独立的可交付成果。现有基准测试在很大程度上没有测试这种能力：删除图像查看工具会使双子座4 Carbon在GDPval上的分数保持不变，而单一格式的评估，例如GDP$.$pdf和GDP$.$xlsx不需要跨文件或模式进行推理。MKA包含跨10个经济部门的200个任务。
可交付成果由沙盒代理自动旋转器根据专家加权标准进行评分，该自动旋转器在我们专家分级研究中与人类领域专家在96.2%的标准判断上达成一致（科恩的$\kappa=0.91$），由加权满意度好评率（WSR）总体评分，并根据上一代模型（攀登WSR）不饱和的前沿标准评分。在我们评估的前沿模型中（双子座4碳、克劳德寓言5.2、克劳德作品5.5和GPT-6阿斯特拉）、克劳德寓言5.2（攀登WSR 56.6%，总WSR 73.3%）和双子座4碳（攀登WSR 54.3%，总WSR 71.9%）得分最高，而碳使用5.7美元\乘以更少的代币。
即使对于最强的模型，攀登WSR仍然低于57%，为多模态代理留下了巨大的空间。

