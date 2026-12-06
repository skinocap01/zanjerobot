# data/

Put raw survey files here (or anywhere else, and point the notebook or CLI at them). Everything in
this folder except this README is git-ignored.

| File | From | Needed? |
| --- | --- | --- |
| `*.sl3` | Lowrance sonar recording | yes |
| `*.BIN` | ArduPilot dataflash log from the same trip | optional; gives Here4 (RTK) positions |

One trip can produce several of each: the sonar starts a new `.sl3` when you restart a recording or the
file rolls over, and the autopilot may split its log into parts. List every `.BIN` from the trip; logs
are matched to sonar pings by time, so they do not need pairing by hand.

## The lab's own surveys

The lab's surveys are on the lab's Teams site. To run [`../surveys.yaml`](../surveys.yaml) as-is, copy
the dated folders here unchanged:

```
data/
  2025-11-07 Canal Test/        Sonar_2025-11-07.sl3
  2025-11-07 Log File/          2025-11-07_AZ_Canal_Dirty.BIN
  2026-02-24 Canal Test/        Sonar_2026-02-24_MesaDr_Clean_*.sl3
  2026-02-24_MesaDr_Logs/       2026-02-24_MesaDr_Clean_*.BIN
  2026-07-07 Canal Test/        Sonar_clean_2026-07-08_08.20.11.sl3, Sonar_dirty_2026-07-07_*.sl3
  2026-07-07 Log Files/         2026-07-08_Phoenix_clean_*.BIN, 2026-7-7_Phoenix_dirty_*_part_1/2.BIN
```

The 2026-07-07/08 recordings are the side-scan object corpus (sections `newsite_reach1_0707` and
`newsite_reach2_tile1..3_0707`, whose centerlines are in `../centerlines/`).
