# Statistical Features and Labels

Let $\tau_i$ denote the timestamp of packet $p_i$. With interval width
$\Delta=5$ seconds, its segment starts at

$$
t_i=\Delta\left\lfloor\tau_i/\Delta\right\rfloor,
\qquad \mathcal P_t=\{p_i:t\leq\tau_i<t+\Delta\}.
$$

Every segment between the first and last packet segments of each UTC day is
retained. Empty segments receive a zero feature vector. The packet reader keeps
the final segment of each input batch until its remaining packets arrive.

The feature set is expanded as

$$
\mathcal B=\mathcal T\cup\mathcal C\cup\mathcal S\cup\mathcal R
\cup\mathcal F_{\mathrm{TCP}},
\qquad |\mathcal B|=8+7+7+8+21=51.
$$

The matrix columns follow the order in the table.

| Columns | Measurements |
|---|---|
| `0:8` | Packet and wire byte totals |
| `8:15` | Address, port, tuple, and flow cardinalities |
| `15:22` | Packet size statistics |
| `22:30` | Packet and byte rates |
| `30:40` | TCP pattern counts |
| `40:50` | TCP pattern proportions |
| `50` | SYN+ACK to SYN-without-ACK ratio |

For groups $g\in\{\mathrm{all,TCP,UDP,other}\}$, let $N_g$ and $B_g$ denote
the packet and byte totals. Then $u=(N_g,B_g)_g$ and the rate vector is $u/5$.
The NumPy calculation is given by

```python
counts = np.concatenate(([len(packets)], Q.sum(axis=0)))
byte_totals = np.concatenate(([length.sum()], length @ Q))
totals = np.column_stack((counts, byte_totals)).ravel()
rates = totals / window_seconds
```

Here, the columns of $Q$ identify TCP, UDP, and other packets.

For a field group $J$, cardinality is defined as
$c_J=|\{\pi_J(p):p\in\mathcal P_t,\ J\text{ is complete}\}|$.
The seven groups are source IP, destination IP, IP pair, source port,
destination port, IP and port tuple, and directional flow. The flow tuple is
`(ip_version, src_ip, dst_ip, protocol, src_port, dst_port)` and uses TCP and UDP
records.

For packet lengths $\ell$, the size vector contains minimum, maximum, mean,
median, population standard deviation, and the 95th and 99th percentiles.
Quantiles use linear interpolation.

## TCP expansion

The pattern set is

$$
\mathrm{TCPF}=\{\mathrm{FIN,SYN,RST,PSH,ACK,URG,ECE,CWR},
\mathrm{SYN}\land\neg\mathrm{ACK},\mathrm{SYN}\land\mathrm{ACK}\}.
$$

For TCP flags $F_i$, the first eight match columns are
$M_{ij}=\mathbf1[(F_i\mathbin{\&}2^j)\ne0]$, with $j=0,\ldots,7$.
The final columns match SYN without ACK and SYN with ACK. Counts, proportions,
and the ratio are obtained by

$$
C_j=\sum_i M_{ij},\qquad P_j=C_j/\max(N_{\mathrm{TCP}},1),\qquad
R=\begin{cases}C_9/C_8,&C_8>0,\\0,&C_8=0.\end{cases}
$$

Thus $\mathcal F_{\mathrm{TCP}}=\bigcup_{f\in\mathrm{TCPF}}\{C_f,P_f\}
\cup\{R\}$ contains 21 measurements. The complete interval vector is
$x_t=[u,c,s,u/5,C,P,R]$.

## Labels and partition

For scheduled attack intervals $[a_j,b_j)$, the label is given by

$$
y_t=\mathbf1[\exists j:t<b_j\land t+5>a_j].
$$

`attack_schedule.csv` contains 44 intervals expressed in UTC Unix seconds.
Stacking the interval vectors produces $X\in\mathbb R^{29393\times51}$.
Monday–Wednesday, Thursday, and Friday supply 17,765, 5,830, and 5,798 rows,
respectively. The split matrices, labels, timestamps, and feature names are
stored in `data/splits_5s.npz`.

```bash
python -m Problem_and_Data.Preprocessing.Preprocessing
```
