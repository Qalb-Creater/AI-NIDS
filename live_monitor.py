import argparse
import subprocess
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
from detection import predict_traffic

BASE = Path("captures")
BASE.mkdir(exist_ok=True)
RESULTS = BASE / "live_results.csv"


def process_batch(interface, seconds):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pcap = BASE / f"live_{timestamp}.pcap"
    flows = BASE / f"live_{timestamp}_flows.csv"
    model_input = BASE / f"live_{timestamp}_model_input.csv"

    print(f"\nCapturing traffic for {seconds} seconds...", flush=True)

    pattern = str(BASE / "live_%Y%m%d_%H%M%S.pcap")

    subprocess.run([
        "tcpdump", "-nn", "-p",
        "-i", interface,
        "-G", str(seconds),
        "-W", "1",
        "-w", pattern
    ], check=True)

    if not pcap.exists() or pcap.stat().st_size < 25:
        print("No usable packets captured.")
        return

    print("Capture completed:", pcap, flush=True)

    print("Generating network flows...", flush=True)
    subprocess.run([
        "cicflowmeter", "-f", str(pcap), "-c", str(flows)
    ], check=True)

    if not flows.exists() or flows.stat().st_size == 0:
        print("No flows generated.")
        return

    print("Converting model features...", flush=True)
    subprocess.run([
        sys.executable, "convert_live_flows.py",
        str(flows), str(model_input)
    ], check=True)

    data = pd.read_csv(model_input)

    if data.empty:
        print("No flows available for prediction.")
        return

    predictions = predict_traffic(data)

    # Preserve network metadata separately from the 78 model features.
    flow_metadata = pd.read_csv(flows)

    if len(flow_metadata) != len(predictions):
        raise ValueError("Flow metadata and prediction row counts do not match.")

    metadata = flow_metadata[
        ["src_ip", "dst_ip", "src_port", "dst_port",
         "protocol", "tot_fwd_pkts", "tot_bwd_pkts",
         "totlen_fwd_pkts", "totlen_bwd_pkts"]
    ].copy()

    protocol_names = {
        1: "ICMP",
        6: "TCP",
        17: "UDP"
    }

    metadata["Protocol"] = (
        pd.to_numeric(metadata["protocol"], errors="coerce")
        .map(protocol_names)
        .fillna("Other")
    )

    metadata["Total Bytes"] = (
        metadata["totlen_fwd_pkts"] +
        metadata["totlen_bwd_pkts"]
    )

    metadata.rename(columns={
        "src_ip": "Source IP",
        "dst_ip": "Destination IP",
        "src_port": "Source Port",
        "dst_port": "Destination Port",
        "tot_fwd_pkts": "Fwd Packets",
        "tot_bwd_pkts": "Bwd Packets"
    }, inplace=True)

    metadata = metadata[
        ["Source IP", "Destination IP", "Source Port",
         "Destination Port", "Protocol", "Fwd Packets",
         "Bwd Packets", "Total Bytes"]
    ]

    output = pd.concat(
        [metadata.reset_index(drop=True),
         predictions.reset_index(drop=True)],
        axis=1
    )

    output.insert(
        0, "Capture_Time",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    output.to_csv(
        RESULTS,
        mode="a",
        header=not RESULTS.exists(),
        index=False
    )

    print("\n===== AI-NIDS LIVE RESULTS =====")
    print("Flows analyzed:", len(output))
    print(output["Prediction"].value_counts().to_string())
    print("Results saved:", RESULTS, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", default="wlp2s0")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    if args.seconds < 1:
        parser.error("--seconds must be at least 1")

    print("AI-NIDS Live Monitoring Backend")
    print("Interface:", args.interface)

    try:
        while True:
            process_batch(args.interface, args.seconds)

            if args.once:
                break

    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
    except Exception as error:
        print("\nMonitoring error:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
