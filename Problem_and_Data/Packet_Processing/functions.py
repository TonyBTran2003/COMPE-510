from scapy.layers.l2 import Ether, Dot3
from scapy.layers.inet import IP, TCP, UDP
from scapy.layers.inet6 import IPv6
import pandas as pd
from scapy.utils import PcapReader


def extractPacketFields(packet, packet_index):
    # Absent header fields are stored as None.
    # r_i = phi(p_i).
    row = {
        "packet_index": packet_index,
        "timestamp": str(packet.time),  # Decimal capture time.
        "captured_len": len(packet.original),
        "wire_len": packet.wirelen,
        "src_mac": None,
        "dst_mac": None,
        "ip_version": None,
        "src_ip": None,
        "dst_ip": None,
        "protocol": None,
        "src_port": None,
        "dst_port": None,
        "ttl": None,
        "tcp_flags": None,
        "tcp_window": None,
    }

    # Ethernet addresses.
    ethernet = packet.getlayer(Ether)
    if ethernet is None:
        ethernet = packet.getlayer(Dot3)
    if ethernet is not None:
        row["src_mac"] = ethernet.src
        row["dst_mac"] = ethernet.dst

    # IP addresses, protocol, and hop count.
    if IP in packet:
        ip = packet[IP]
        row["ip_version"] = 4
        row["src_ip"] = ip.src
        row["dst_ip"] = ip.dst
        row["protocol"] = ip.proto
        row["ttl"] = ip.ttl
    elif IPv6 in packet:
        ip = packet[IPv6]
        row["ip_version"] = 6
        row["src_ip"] = ip.src
        row["dst_ip"] = ip.dst
        row["ttl"] = ip.hlim  # IPv6 hop limit.

        # Follow IPv6 extension headers to the transport protocol.
        layer = ip
        while hasattr(layer, "nh"):
            row["protocol"] = layer.nh
            layer = layer.payload

    # Transport ports and TCP fields.
    if TCP in packet:
        tcp = packet[TCP]
        row["protocol"] = 6
        row["src_port"] = tcp.sport
        row["dst_port"] = tcp.dport
        row["tcp_flags"] = int(tcp.flags)
        row["tcp_window"] = tcp.window
    elif UDP in packet:
        udp = packet[UDP]
        row["protocol"] = 17
        row["src_port"] = udp.sport
        row["dst_port"] = udp.dport

    return row


def readPackets(filename, batch_size=10000, max_packets=None, start_index=0):

    rows = []
    with PcapReader(str(filename)) as capture:
        for i, packet in enumerate(capture):
            # packet_index = previous packet count + local index.
            row = extractPacketFields(packet, start_index + i)
            rows.append(row)

            if len(rows) == batch_size:
                # T_batch = [r_1; ...; r_b].
                yield pd.DataFrame(rows)
                rows = []

            if max_packets is not None and i + 1 >= max_packets:
                break

    # Write the remaining records.
    if rows:
        yield pd.DataFrame(rows)
