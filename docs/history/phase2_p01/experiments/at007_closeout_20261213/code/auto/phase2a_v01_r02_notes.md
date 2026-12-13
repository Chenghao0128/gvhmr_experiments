# r02执行说明

仅修正误删的开发版本，未通过整体开发验收。不要冻结或跑泛化。原v01文件和旧结果不变。

本地脚本：E:\SAI_work\云电脑文件\AB_auto_v01\scripts\phase2a_v01_r02.py

将这个新文件上传到云端 /home/dexcel/chenhao_hhi/diagnostics/HHI-P01-AT007/ ，与原版并存。

云端Bash执行：

```bash
T3="$HOME/chenhao_hhi/envs/at007-t3/bin/python"
SCRIPT="$HOME/chenhao_hhi/diagnostics/HHI-P01-AT007/phase2a_v01_r02.py"
"$T3" "$SCRIPT" selftest && "$T3" "$SCRIPT" dev
```

输出仍在 /home/dexcel/chenhao_hhi/work/AB_auto_v01/dev/ 的新时间戳目录，不覆盖首轮。此次主要验证008和girlwalkchat稳定主轨不再被计数变化误删；白外套漏接问题尚未解决，不能预期已通过。完成后回传日志，按实际DEV_RUN_COMPLETE路径同步对应新目录。
