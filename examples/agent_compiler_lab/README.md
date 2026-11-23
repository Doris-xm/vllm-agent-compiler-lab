# Agent Compiler Lab

本目录提供 DeepSeek V4.1 Flash 在 H20 上的 Triton 算子替换配置、数值检查和采集工具。

- [启用方式、算子映射和安装步骤](../../docs/features/agent_compiler_lab.md)
- [迁移来源及基线提交](configs/migration-provenance.json)
- [Liger 固定版本及文件校验](configs/liger-library-provenance.json)
- [FlagGems 固定提交及文件校验](configs/flaggems-library-provenance.json)
- [FlagGems-vllm TopK 固定提交及文件校验](configs/flaggems-vllm-library-provenance.json)

运行代码位于 `vllm/agent_compiler_lab/`。`checks/` 中的数值及 Worker 检查通过已安装的 fork 导入算子。
运行入口、检查脚本、固定版本和输入规格配置随代码管理。
历史结果保存在本机 `results/`；模型权重、缓存、GPU trace 和运行日志保存在 `/data/dxm` 下。
