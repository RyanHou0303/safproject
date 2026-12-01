NVDA MBO 数据包：2026-10-16 至 2026-11-27

来源：Databento，Nasdaq TotalView-ITCH（XNAS.ITCH），schema=mbo。
标的：NVDA。sessions.csv 列出本次研究的 30 个交易日。
2026-11-26 感恩节休市；2026-11-27 是 13:00（纽约时间）收盘的半天市。

data/ 中是原始、按 UTC 日拆分的 .dbn.zst 文件，无需先解压 zstd。
请求保留全天消息，以供订单簿初始化；实际分析时段见 sessions.csv。
文件按 UTC 日拆分，可能出现周六命名的文件，对应纽约时间前一天的盘后消息。
请转换到纽约时间，再按 sessions.csv 选取分析日期和时段；不要只按文件名截取。
UTC 时间戳需转换为 America/New_York，并注意该区间跨越夏令时切换。
这是 Nasdaq 单场所数据，不能直接当作全市场 NBBO。

读取方法（不需要 API key，也不会产生下载费用）：
  python -m pip install databento
  python read_example.py

订单簿重建请保留记录原始顺序，不要只按时间戳重排。
原始 price 使用 1e-9 美元的整数单位，时间戳使用 Unix 纳秒。
symbol/instrument_id 映射包含在 DBN 元数据中。

每个原始文件已对照供应商 SHA-256 和文件大小校验。
已检查 DBN 数据集、schema、symbol 和各交易日首批记录。
完整订单簿回放及模型结果尚未验证。
checksums.csv 提供 data/ 文件的字节数和 SHA-256，供接收方核对。
