KO MBO data bundle: 2026-10-16 to 2026-11-27

Source: Databento, Nasdaq TotalView-ITCH (XNAS.ITCH), schema=mbo.
Symbol: KO. sessions.csv lists the 30 trading days in this study.
2026-11-26 is the Thanksgiving holiday; 2026-11-27 is a half day closing at 13:00 New York time.

data/ holds the raw .dbn.zst files split by UTC day; no need to decompress the zstd first.
The request keeps full-day messages so the order book can be initialized; the analysis window is in sessions.csv.
Because files are split by UTC day, Saturday-named files can appear; they hold the prior New York day's after-hours messages.
Convert to New York time and select analysis dates and hours from sessions.csv; do not select by file name alone.
UTC timestamps must be converted to America/New_York, and the range crosses the daylight saving change.
This is single-venue Nasdaq data and is not the consolidated NBBO.

To read (no API key needed, no download charge):
  python -m pip install databento
  python read_example.py

For book reconstruction, keep records in their original order; do not re-sort by timestamp.
Raw price is an integer in units of 1e-9 USD, and timestamps are Unix nanoseconds.
The symbol/instrument_id mapping is in the DBN metadata.

Every raw file was checked against the vendor SHA-256 and file size.
DBN dataset, schema, symbol, and the first records of each trading day were checked.
Full order-book replay and model results have not been validated.
checksums.csv gives the byte count and SHA-256 of each file in data/ for the recipient to verify.
