# 第三方源码与复现

third_party/verl-v0.6.0 是独立 Git 工作树。核查时版本 v0.6.0，提交 ddd86f527a4af75095e4677b02b5aa272913a088，工作树干净。源仓库为 https://github.com/verl-project/verl.git 。该版本根目录 LICENSE 为 Apache License 2.0，Notice.txt 标注 Copyright 2023-2024 Bytedance Ltd. and/or its affiliates。项目仅引用该本地工作树，未将其或 .git 作为子仓库提交。保留上游 LICENSE 和 Notice.txt，派生 Trainer 仅在 outputs 下构建。分发派生源码时需保留适用声明与许可证并标明修改。

本机 third_party/dapo_import/recipe 为相对符号链接，指向 ../verl-v0.6.0/recipe。全新副本在项目根目录执行以下命令。现有工作树无需再克隆。

~~~bash
mkdir -p third_party/dapo_import
git clone --branch v0.6.0 --depth 1 https://github.com/verl-project/verl.git third_party/verl-v0.6.0
test "$(git -C third_party/verl-v0.6.0 rev-parse HEAD)" = ddd86f527a4af75095e4677b02b5aa272913a088
ln -s ../verl-v0.6.0/recipe third_party/dapo_import/recipe
python scripts/build_v2_budget.py
~~~

模型、原始数据、日志、迁移备份及本机凭据不随项目提交。模型与数据的使用条件分别以上游发布条款为准。src/data 为数据处理源码，根目录 data 为数据文件。
