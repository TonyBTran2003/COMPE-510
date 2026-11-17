# Packet Extraction

Scapy reads the five CICIDS2017 captures and extracts one record per packet.
The capture files are stored in `pcap/` at the repository root.
For packet $p_i$, the record is given by $r_i=\phi(p_i)$. The extracted fields are
listed below in their stored order.

| Group | Fields |
|---|---|
| Capture | `packet_index`, `timestamp`, `captured_len`, `wire_len` |
| Ethernet | `src_mac`, `dst_mac` |
| IP | `ip_version`, `src_ip`, `dst_ip`, `protocol` |
| Transport | `src_port`, `dst_port` |
| Remaining headers | `ttl`, `tcp_flags`, `tcp_window` |

The timestamp retains its original decimal precision. Absent fields are stored
as missing values. The packet index increases across capture files.

Records are collected in batches of 10,000 and stacked as

$$
R_b=[r_{i_1};r_{i_2};\ldots;r_{i_b}].
$$

Each batch is written to `data/packets.csv.partial`. After the captures have
been processed, this file replaces `data/packets.csv`. The full table contains
56,370,702 records and occupies approximately 6.6 GB.

```bash
python -m Problem_and_Data.Packet_Processing.PacketProcessing
```
