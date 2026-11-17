from pathlib import Path

from Problem_and_Data.Packet_Processing.functions import *


def savePacketTable(packets, filename, first_batch):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if first_batch else "a"
    packets.to_csv(filename, mode=mode, header=first_batch, index=False)


def main():
    folder = Path(__file__).resolve().parent
    capture_folder = folder.parents[1] / "pcap"
    output_file = folder / "data" / "packets.csv"
    temporary_file = output_file.with_suffix(".csv.partial")

    filenames = [
        "Monday-WorkingHours.pcap",
        "Tuesday-WorkingHours.pcap",
        "Wednesday-workingHours.pcap",
        "Thursday-WorkingHours.pcap",
        "Friday-WorkingHours.pcap",
    ]

    num_packets = 0
    for filename in filenames:
        print("Reading", filename)

        for packets in readPackets(capture_folder / filename, start_index=num_packets):
            savePacketTable(packets, temporary_file, first_batch=(num_packets == 0))
            num_packets = num_packets + len(packets)
            print(f"Saved {num_packets:,} packets")

    if num_packets:
        temporary_file.replace(output_file)
    print("Output:", output_file)


if __name__ == "__main__":
    main()
