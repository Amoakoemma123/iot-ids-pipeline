# Packet-level check on CIC-IDS2017 (Paper 2, Section 5.1 and Supplement S23)

This folder tests whether the paper's action-to-feature map for CIC-IDS2017 matches what the flow exporter computes
from real packets. It takes a sample of attack flows from the dataset's Friday capture and applies the attacker's
actions to their packets: padding, added packets, delay, and the variant with destination acknowledgements. It then
extracts the flows again with CICFlowMeter 4.0 and compares the result with the map's prediction and with the
undefended models' decisions.

## Inputs (not included)

- `raw/Friday-WorkingHours.pcap` (8.8 GB, pcapng): from the PCAPs of the CIC-IDS2017 dataset, on its official page.
- CICFlowMeter 4.0 source: the public GitHub repository (`CanadianInstituteForCybersecurity/CICFlowMeter`). Put it
  in `tools/docker/CICFlowMeter`.
- Docker. The image builds CICFlowMeter on Java 8 with libpcap: `tools/docker/Dockerfile`.
- The paper's models (`experiments/paper2_adv_v2/models_v3`) and the CIC-IDS2017 data used to train them.

## Steps

```sh
docker build -t cfm tools/docker
docker run --rm -v "$PWD/raw:/in:ro" -v "$PWD/work/orig_flows:/out" cfm                # 1. flows of the capture (about 1 h)
python -I replay_cic.py select                                                       # 2. label, sample, cheapest evading actions
python -I replay_cic.py cut                                                          # 3. cut the sampled flows from the capture
docker run --rm -v "$PWD/work/pcaps_orig:/in:ro" -v "$PWD/work/orig_cut_flows:/out" cfm   # 4. records of the cuts
python -I replay_cic.py rewrite                                                      # 5. apply the actions to the packets
docker run --rm -v "$PWD/work/pcaps:/in:ro" -v "$PWD/work/mod_flows:/out" cfm         # 6. records of the modified packets
python -I replay_cic.py compare                                                      # 7. map vs packets, model decisions
python -I paper_values.py                                                            # 8. numbers and Table S23 for the paper
```

`results/selection.json` and `results/validation.json` are the outputs of steps 2 and 7. They are enough to
rerun step 8.

## Points to know

- **Exporter version.** CICFlowMeter 4.0 is not the version that produced the published CIC-IDS2017 records. It does
  not count Ethernet padding as payload, and it reports the four subflow features as zero; in the published data they
  equal the flow totals. The scripts set the subflow features to the totals before applying the models.
- **Timestamps.** CICFlowMeter 4.0 writes the start time as `dd/MM/yyyy hh:mm:ss a` in the container's time zone.
  The container runs in UTC.
- **TCP flows.** CICFlowMeter 4.0 ends a TCP flow at the first FIN, so the closing packets form a separate record.
  The actions change only the packets of the record itself.
- **Written packets.** scapy keeps a packet's original wire length when writing it. The scripts reset it, because
  CICFlowMeter discards packets whose captured length exceeds their wire length.
