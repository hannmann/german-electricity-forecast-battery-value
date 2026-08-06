# Data snapshot

`snapshot/smard_hourly_2021_2024.csv.gz` contains the processed hourly input used for the
published result. It includes Germany-Luxembourg day-ahead prices and German day-ahead load
forecasts for 2021-2024.

- Source: Bundesnetzagentur | SMARD.de
- Retrieved: 2026-08-06
- Licence: CC BY 4.0
- SHA-256: `13a2f029bbc7e0067f7c687789d027ed3acb5dec206191603d45196dad9f3a20`

The snapshot is committed because SMARD historical downloads can be regenerated and may contain
later revisions. `make reproduce` uses this fixed file. `make refresh-data` explicitly downloads
the latest available series and replaces the snapshot.
