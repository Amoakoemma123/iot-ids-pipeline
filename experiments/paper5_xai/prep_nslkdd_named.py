"""P5 stage 2 (2026-12-23): NSL-KDD with its named features. The pipeline's dataset3/NSL_KDD.csv has anonymised,
pre-normalised columns (feat_0..37), so no attacker threat model can be stated on it. Source: public KDDTrain+.txt
(125,973 rows = the official count; mirror github.com/defcom17/NSL_KDD), mapped to the usual 5 categories.
    python experiments/paper5_xai/prep_nslkdd_named.py <KDDTrain+.txt> <out.csv>
"""
import sys
import pandas as pd

COLS = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
        'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
        'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
        'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
        'dst_host_srv_rerror_rate', 'label', 'difficulty']
CAT = {'dos': 'back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb',
       'probe': 'satan ipsweep nmap portsweep mscan saint',
       'r2l': 'guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess '
              'snmpgetattack httptunnel sendmail named worm',
       'u2r': 'buffer_overflow loadmodule rootkit perl sqlattack xterm ps'}
MAP = {a: c for c, s in CAT.items() for a in s.split()}
MAP['normal'] = 'normal'

df = pd.read_csv(sys.argv[1], header=None, names=COLS)
df['attack_type'] = df.pop('label').map(MAP)
assert df['attack_type'].notna().all(), 'unmapped labels'
df = df.drop(columns=['difficulty'])     # annotation of the benchmark, not a traffic feature
df.to_csv(sys.argv[2], index=False)
print(len(df), df['attack_type'].value_counts().to_dict())
