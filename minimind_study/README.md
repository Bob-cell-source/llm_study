**学习路线**

你的目标如果是“借 `minimind` 搞清楚大模型训练流程”，最好的方式不是从 README 从头读到尾，而是按“先主线、后分支”的顺序推进。这个项目很适合这样学，因为它的结构比较直。

**第 0 阶段：先建立全景图**
先只看 [README.md](/root/minimind/README.md) 这几部分：

- “从0开始自己训练”
- “数据介绍”
- “主要训练（必须）”
- “其它训练阶段（可选）”

这一阶段不要抠细节，只回答两个问题：

- 这个项目包含哪些训练阶段？
- 每个阶段的输入数据、输出权重大概是什么？

你应该先形成这条主线：

`Tokenizer -> Pretrain -> SFT -> DPO -> Reason -> PPO/GRPO/SPO -> 推理/部署`

**第 1 阶段：先读模型，不先读训练**
先精读 [model_minimind.py](/root/minimind/model/model_minimind.py)。

阅读顺序建议是：

1. `MiniMindConfig`
2. `RMSNorm`
3. `precompute_freqs_cis` / `apply_rotary_pos_emb`
4. `Attention`
5. `FeedForward` / `MOEFeedForward`
6. `MiniMindBlock`
7. `MiniMindModel`
8. `MiniMindForCausalLM.forward`

这一阶段你要搞懂：

- 模型输入是 `input_ids`，不是原始文本
- 模型主体就是 embedding + 多层 transformer block + lm head
- loss 本质上是 causal language modeling 的 next-token prediction
- MoE 只是 FFN 的一个替换版本，不改变整体训练主线

如果这一层没看明白，后面的训练脚本都会像“调参脚本”。

**第 2 阶段：再读数据，理解不同训练阶段到底喂了什么**
精读 [lm_dataset.py](/root/minimind/dataset/lm_dataset.py)。

按这个顺序看：

1. `PretrainDataset`
2. `SFTDataset`
3. `DPODataset`
4. `RLAIFDataset`

这是整个项目最关键的一个文件之一。你要重点盯住：

- 原始数据长什么样
- tokenizer / chat template 怎么把数据转成文本
- 文本怎么转成 `input_ids`
- `labels` 是怎么构造的
- 哪些 token 参与 loss，哪些不参与

这一层一旦懂了，你对“预训练、SFT、DPO 到底差在哪”会非常清楚。

**第 3 阶段：读训练公共骨架**
精读 [trainer_utils.py](/root/minimind/trainer/trainer_utils.py)。

这里要看懂 5 件事：

- `init_model`：模型和 tokenizer 怎么初始化
- `lm_checkpoint`：怎么保存和恢复训练状态
- `get_lr`：学习率怎么调度
- `init_distributed_mode`：怎么支持 DDP
- `SkipBatchSampler`：断点续训时怎么跳过已训练 batch

这一层的作用是把你从“只懂算法”推进到“知道训练工程怎么落地”。

**第 4 阶段：先吃透主线训练**
先只看两份脚本：

- [train_pretrain.py](/root/minimind/trainer/train_pretrain.py)
- [train_full_sft.py](/root/minimind/trainer/train_full_sft.py)

建议顺序：

1. 先看 `train_pretrain.py`
2. 再看 `train_full_sft.py`
3. 对照它们的差异回头再看 `PretrainDataset` 和 `SFTDataset`

你要重点比较：

- 数据集类不同
- `from_weight` 的默认值不同
- `max_seq_len`、学习率、batch size 不同
- loss 形式看起来相似，但监督范围不同

这一阶段吃透以后，你就已经掌握了大模型训练里最核心的两段：

- 从无到有学语言
- 从基础语言模型变成对话模型

**第 5 阶段：补上推理闭环**
看 [eval_llm.py](/root/minimind/eval_llm.py)。

这里的目标不是学推理优化，而是把整个流程闭环：

- 训练好的权重怎么加载
- `pretrain` 权重和 `full_sft` 权重在推理时有什么区别
- chat template 在推理时怎么用
- 为什么同一个模型，换不同权重前缀，行为会不一样

如果你能把 `train_full_sft.py` 和 `eval_llm.py` 对起来看，项目主线基本就通了。

**第 6 阶段：看偏好优化，不急着上 RL**
先看 [train_dpo.py](/root/minimind/trainer/train_dpo.py)。

这一阶段的目标不是推公式，而是先读懂代码逻辑：

- 为什么需要 `chosen/rejected`
- 为什么同时有 policy model 和 ref model
- DPO 优化的是“相对偏好”而不是普通 token CE loss
- 它是在 `full_sft` 基础上继续训练，不是重新开始

读 DPO 时，建议反复对照 [lm_dataset.py](/root/minimind/dataset/lm_dataset.py) 里的 `DPODataset`。

**第 7 阶段：看推理模型训练**
看 [train_reason.py](/root/minimind/trainer/train_reason.py)。

这部分很适合帮助你建立一个重要认识：

- 很多“推理模型训练”，第一步其实还是 SFT/蒸馏
- 它和普通 SFT 的区别，很多时候不是结构变了，而是数据格式和 loss 重点变了

这个文件里最值得关注的是：

- `<think>` / `<answer>` 标签的处理
- 特殊标记位置的损失加权

**第 8 阶段：最后看强化学习**
最后再看：

- [train_ppo.py](/root/minimind/trainer/train_ppo.py)
- [train_grpo.py](/root/minimind/trainer/train_grpo.py)
- [train_spo.py](/root/minimind/trainer/train_spo.py)

这一部分放最后，不然非常容易被术语和公式带偏。

这里你的学习重点应该是工程主流程，而不是先啃理论：

- actor 如何生成样本
- reward 怎么算
- critic 做什么
- old policy / ref policy 分别做什么
- 每一步 update 更新的是谁

先抓住“训练循环”框架，再补 PPO/GRPO/SPO 的理论差异。

**Tokenizer 怎么学**
这个项目有 tokenizer 训练脚本，但不建议你一开始先看它。

相关文件是：

- [train_tokenizer.py](/root/minimind/trainer/train_tokenizer.py)
- [tokenizer.json](/root/minimind/model/tokenizer.json)
- [tokenizer_config.json](/root/minimind/model/tokenizer_config.json)

建议放在主线都看完之后再看。原因是：

- tokenizer 不是这个项目训练主线里最难的部分
- 先学模型和训练阶段，更容易建立全局理解
- 回头看 tokenizer，你会更明白为什么 chat template、special token、bos/eos 设计会影响整个训练链路

**推荐节奏**
如果你自己看，我建议按这个节奏：

1. 第 1 天：`README`
2. 第 2 天：`model_minimind.py`
3. 第 3 天：`lm_dataset.py`
4. 第 4 天：`trainer_utils.py + train_pretrain.py`
5. 第 5 天：`train_full_sft.py + eval_llm.py`
6. 第 6 天：`train_dpo.py + train_reason.py`
7. 第 7 天：`train_ppo.py / train_grpo.py / train_spo.py`
8. 第 8 天：`train_tokenizer.py / train_lora.py / train_distillation.py`

**学习时每个文件都问自己这 6 个问题**
- 这个文件在训练链路里处于哪一步？
- 输入是什么？
- 输出是什么？
- loss 是怎么定义的？
- 它依赖前一阶段什么权重？
- 训练完会给下一阶段什么权重？

**最后的建议**
先把这条主线看透就够了：

- [model_minimind.py](/root/minimind/model/model_minimind.py)
- [lm_dataset.py](/root/minimind/dataset/lm_dataset.py)
- [trainer_utils.py](/root/minimind/trainer/trainer_utils.py)
- [train_pretrain.py](/root/minimind/trainer/train_pretrain.py)
- [train_full_sft.py](/root/minimind/trainer/train_full_sft.py)
- [eval_llm.py](/root/minimind/eval_llm.py)

这 6 个文件吃透，你对这个项目的核心训练流程就已经掌握了。后面的 DPO、Reason、PPO 本质上都是在这条主线上做扩展。

如果你需要，我下一条可以继续给你整理一版“每个文件看什么，不用逐行抠”的阅读提纲。