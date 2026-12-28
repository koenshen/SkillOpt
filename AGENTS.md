## 服务器操作规则（必须遵守）

- **不准直接修改服务器上的任何内容**：不得在服务器上新建、编辑、上传文件（包括 scp、heredoc 写文件、/tmp 临时脚本、~/ 下的配置文件）。
- 所有代码改动必须在本地 Mac/Window 电脑的仓库中完成，流程：
  1. 先 `git fetch`，确保本地与 `origin/main` 同步、是最新代码；
  2. 本地修改并 `git commit`（保证 git 有记录可查），`git push origin main`；
  3. 再到服务器上 `git pull --ff-only` 更新。
- 所有远程操作都在本地 Mac/Window 电脑上通过 `ssh cpu ...` / `ssh gpu ...` 执行。只读分析脚本通过标准输入传给远程解释器（如 `ssh cpu 'python3 - <<EOF ... EOF'`），不要上传文件。
- 不擅自启动实验；启动、停止作业或删除结果前先征得用户同意。

### ssh cpu 直连 GitHub 失败时

当服务器通过 HTTPS 访问 GitHub 超时或连接中断时，改用临时 SSH 反向端口转发。确认服务器仓库在 `main` 分支，且 `origin` 使用 `https://github.com/`，再从本地执行以下命令。示例使用 SkillOpt 的仓库路径。

```sh
ssh -o ExitOnForwardFailure=yes -R 127.0.0.1:443:github.com:443 cpu 'cd /data/github/SkillOpt && git -c http.curloptResolve=github.com:443:127.0.0.1 fetch origin main && git pull --ff-only . refs/remotes/origin/main'
```

仅本次 `git fetch` 经本地电脑访问 GitHub，保留 HTTPS 证书校验。随后从刚更新的 `origin/main` 快进，避免再次直连。SSH 退出后转发自动关闭。若服务器的 443 端口已被占用，不要停止现有服务。鉴权失败或分支分叉时，单独排查原因。

## 本项目的八个独立算法

- **SkillOpt、SkillGen、SkillLens、SkillOpt-Lite、EvoSkill、GraphSkillEvo、SkillCome、GRASP 是八个独立算法。** 每个方法在自己的仓库维护可独立运行的实现，包括数据读取、题面构造、训练、验证、测试和评分。禁止在这些方法之间提取公用模块、跨仓库导入代码或调用另一个方法的运行脚本。
- SearchQA 对照实验只共用 CPU 服务器上已有的数据。固定使用 SkillOpt 实验的 400 道 train、200 道 dev 和 1,400 道 test，对齐题目 ID 和顺序、给模型的搜索片段及其截断规则、答案提取和多参考答案 EM/F1。用相同输入分别运行各自实现并比对结果，验证口径一致。
- 各方法保留自己的训练参数、skill 生成方式和 dev 的用途。为其他 baseline 接入任务时，可以只读参考 SkillOpt；改动限于用户点名的仓库，不为代码复用改动已经可运行的 SkillOpt。
