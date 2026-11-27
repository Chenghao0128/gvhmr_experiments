# ��һ�� 13 ���������Ż����������

����Ŀ���ǰ����������������ɺ�ѡ��ͳһ���ա�ԭʼ GVHMR ���������
`outputs/batch_video_baseline` �� `outputs/batch_video_static_retry`��
��ѡ�汾����д�����Ŀ¼���κ���ֵͨ������Ҫ���ԭƬ����Ⱦ��

## ��ʵ�ֵ������׶�

```mermaid
flowchart TD
    A[13 ������] --> B[��֡��������]
    B --> C[�������Ϲ滮]
    C --> D[�����ѡ����]
    D --> E[�������ն���]
    E --> F{��ֵ��ԭƬ���}
    F -->|ͨ��| G[����ɽ�������]
    F -->|δͨ��| H[����Ϊ��Ϻ�ѡ]
```

1. `run_baseline13_pilot.py` �� 13 ������������Դ��ViTPose���� IoU����ͶӰ�ͳ���
2. `plan_baseline13_repairs.py` �����������˫�˹ؼ��㽨�����������䡣��ά���غ�ֻ���ڶ�λ�쳣����ȷ�����������
3. `run_baseline13_pose_trials.py` ��**���˹�ȷ�����������**�Ķ̴������ɶ�����ѡ��������ԭ��Ƶ�ļ�������ָ�����ﲢ��¼��ֵ�ż���
4. `audit_baseline13_cohort.py` ���� 13 ���������ѡ�����ͳһ���С��������Զ�ͨ����ѡ��
5. `build_baseline13_shared_candidates.py` Ϊ��������/���������ϵ���Ŀ���ɹ����任��ѡ����̬��λ����ʹ��ͬһ������ꣻ�ƶ���λ�� A �� `incam��global` ��֡��������任ͬʱ������ A/B�����߶���������֤����ʵ���磬δ�޸ĵ�����̬��Ӵ���

## �������������ѡ

```bash
python inputs/batch_hhi/build_baseline13_shared_candidates.py \
  --pilot-report outputs/pilot_optimization_v01/run_bLsVIq/diagnostics/pilot_report.json \
  --repair-plan outputs/pilot_optimization_v01/run_bLsVIq/baseline13_repair_plan_v01.json \
  --output-root outputs/experiments/baseline13_shared_candidate_v01
```

`candidate_queue.csv` �г� 13 �������ɻ����״̬��ÿ��������Ŀ��
`shared_candidate_motion.npz` �� `candidate_audit.json`��ͬ�� incam ��˫����� Root ���뾭��ͬ����任���ֲ��䡣��������� `global` �ϲ������겻һ�£���ͬ�� incam ������Ȼ�Ӵ������������������

## �������ӻ�

```bash
python inputs/batch_hhi/render_baseline13_shared_candidates.py \
  --candidate-root outputs/experiments/baseline13_shared_candidate_v01
```

�ű�ֻ��Ⱦ���ɵĺ�ѡ��ÿ�����һ�� `preview_shared_compare.mp4`����ԭƬ��˫�� incam���ң���ͬ�任������ˣ���`render_summary.json` ��¼�ɹ���ʧ�ܡ��Ҳ�ذ�����ڻ���չʾ������ `DISPLAY FLOOR UNVALIDATED`�����ý��䵱���Ѳ����ĵ��档�ƶ���ͷ���Ҳ��� A ���ƶ� global ��Ϊ�ο������������������߶�Ư�ơ�

## ��������

�� GVHMR ��Ŀ¼�� `gvhmr` �������У�

```bash
python inputs/batch_hhi/audit_baseline13_cohort.py \
  --pilot-report outputs/pilot_optimization_v01/run_bLsVIq/diagnostics/pilot_report.json \
  --repair-plan outputs/pilot_optimization_v01/run_bLsVIq/baseline13_repair_plan_v01.json \
  --candidate-root outputs/experiments/baseline13_pose_trials_v02 \
  --output-dir outputs/pilot_optimization_v01/run_bLsVIq/cohort_audit_v01
```

��� `cohort_queue.csv` �� `cohort_audit.json`������״̬��������������ϡ����������ϡ���ά��������ˡ�����/�ֲ�������ʵ�顢��ѡ��ֵʧ�ܣ��Լ���ѡ����ԭƬ���ա�

## ��ѡʹ�ù���

- ��ʱ��ʧ�졢���ܶ� ID ����Ƶ�Ⱥ˶Ը��٣�ViTPose ����������������ȷ�ʡ�
- ��ʱ��ά�Ǽܻ��˿ɳ������δ�������Ĺ۲Ⲣ���ƣ����������ڵ���ͶӰ�����Ч������δ����֡��ԭƬ�����ա�
- �̶���λʱ������ͬ�� `incam` �ɹ�������ο���ͬһ����任�ɶ����ѡ���档Ԥ��ŵ���ϵ�ƽ�治�����ⲿ�궨����ʵ���档
- �ƶ���ͷ�����ȼ��鹲ͬ����˶������� `smpl_params_global` ��֡�ϲ�ֻ��չʾ�����ǹ�ͬ�������ꡣ
- �Ӵ����ŵ׼�������ͶӰӦ��ͬ����������ͨ�������������ݻ��ά���϶Ȼ�ȡ����ָ����ơ�
- Girlhug V08 �� 013 �Ĳ�������������Ƶ��ֻǨ�ƺ�ѡ���������շ�����

Ŀǰ���� 13 ��������δ�ﵽ�������������кͿɸ��ú�ѡ����ѽ�������һ�׶��ǰ�·��ʵ�ָ����Զ���ѡ��������¼�ɹ��ʼ�ʧ��ԭ��
