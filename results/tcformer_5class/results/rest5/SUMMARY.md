# 5-class TCFormer (rest + 4 MI), K1, 2026-12-11 11:54

- trainings: 54 | epochs 500 | aug sr+mirror on MI only: True | balance rest True | window {'win_s': 3.5, 'mi_offset': 0.5, 'rest_guard': 0.0}
- windows per session: 570 on average (282 rest)

| norm | model | condition | 5-class acc | bal. acc | MI-vs-rest bal. | sensitivity | specificity | AUC | 4-class MI | rest recall |
|---|---|---|---|---|---|---|---|---|---|---|
| ea | share_trans | stored | 76.1 ± 13.0 | 68.7 ± 15.2 | 90.4 ± 10.9 | 91.9 ± 10.4 | 88.8 ± 12.4 | 98.0 ± 2.2 | 67.9 ± 15.6 | 88.8 ± 12.4 |
| ea | share_trans | off|RE|adabn | 74.0 ± 6.0 | 72.6 ± 9.2 | 87.8 ± 7.1 | 99.3 ± 0.7 | 76.3 ± 13.8 | 98.2 ± 1.6 | 72.1 ± 13.1 | 76.3 ± 13.8 |
| ea | share_trans | on|cum | 73.8 ± 5.9 | 72.0 ± 8.9 | 88.1 ± 6.9 | 99.2 ± 0.7 | 76.9 ± 13.4 | 98.2 ± 1.7 | 71.3 ± 12.7 | 76.9 ± 13.4 |
| ea | share_trans | on|cum|past | 73.3 ± 5.6 | 71.7 ± 8.8 | 87.6 ± 7.0 | 99.2 ± 0.7 | 76.0 ± 13.5 | 98.1 ± 1.7 | 71.2 ± 12.7 | 76.0 ± 13.5 |
| ea | share_trans | on|ema | 73.9 ± 5.7 | 71.3 ± 8.7 | 88.8 ± 6.3 | 99.3 ± 0.7 | 78.4 ± 12.1 | 98.3 ± 1.7 | 70.0 ± 12.4 | 78.4 ± 12.1 |
| ea | base | stored | 74.8 ± 17.5 | 68.0 ± 18.7 | 89.9 ± 14.0 | 93.2 ± 10.4 | 86.6 ± 17.8 | 98.2 ± 2.2 | 67.1 ± 17.0 | 86.6 ± 17.8 |
| ea | base | off|RE|adabn | 74.5 ± 6.2 | 72.5 ± 9.6 | 88.6 ± 6.2 | 99.3 ± 0.6 | 77.9 ± 12.0 | 98.6 ± 1.4 | 71.6 ± 13.4 | 77.9 ± 12.0 |
| ea | base | on|cum | 74.6 ± 6.0 | 71.9 ± 9.4 | 89.3 ± 6.2 | 99.3 ± 0.7 | 79.3 ± 11.9 | 98.6 ± 1.5 | 70.4 ± 13.1 | 79.3 ± 11.9 |
| ea | base | on|cum|past | 74.3 ± 5.9 | 71.7 ± 9.3 | 88.9 ± 6.2 | 99.2 ± 0.8 | 78.6 ± 12.0 | 98.5 ± 1.5 | 70.4 ± 13.0 | 78.6 ± 12.0 |
| ea | base | on|ema | 75.0 ± 6.4 | 72.0 ± 9.4 | 89.7 ± 6.1 | 99.3 ± 0.8 | 80.1 ± 11.6 | 98.7 ± 1.5 | 70.5 ± 12.7 | 80.1 ± 11.6 |

Mean ± SD over subjects (seeds averaged per subject), session E, all windows. Figures: fig1-fig4 in this folder.