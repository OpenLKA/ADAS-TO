# ADAS-TO human annotations

Human review labels collected with the ADAS-TO annotation app (human-in-the-loop: the machine proposes a candidate, a reviewer confirms or corrects it).

Each `<task>.jsonl` row: `clip` (same id as the released clips: `<car>/driver_NNN/route_NNN/<clip>`), `task`, `label` (raw reviewer answer), `labels` (list form), `predicted` (machine candidate shown to the reviewer), `sub_type`, `ts` (UTC time of the answer). A clip can appear in several tasks and, within a task, more than once (later answer wins).

| task | rows | clips |
|---|---:|---:|
| task_context_validation | 1,032 | 984 |
| unknown_relabel | 1,515 | 1,440 |
| unknown_lane_change | 1,608 | 1,489 |
| unknown_stop | 1,418 | 1,337 |
| unknown_stop_brake | 99 | 93 |
| unknown_turn | 966 | 907 |
| unknown_lowspeed | 110 | 100 |
| cover_review | 17 | 14 |
| cover_spotcheck | 5,574 | 5,335 |
| cover_harsh | 52 | 50 |
| cover_dispute | 37 | 36 |
| blind_audit | 344 | 325 |
| lane_change_spotcheck | 116 | 100 |
| lane_change_spotcheck2 | 102 | 100 |
| turn_spotcheck | 105 | 100 |
| stop_spotcheck | 101 | 100 |
| reversing_check | 10 | 10 |
| safety_review | 725 | 672 |
| safety_review_supplement | 306 | 289 |
| lateral_review | 169 | 158 |
| lateral_other | 101 | 95 |
| lateral_off_subtype | 210 | 194 |
| no_lead_check | 21 | 20 |
| threat_onset | 113 | 101 |
| threat_gray | 25 | 22 |
| rapid_closing_boundary | 13 | 12 |
| showcase | 46 | 40 |
| cutin_triage | 148 | 145 |
