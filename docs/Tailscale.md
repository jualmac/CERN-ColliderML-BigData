# Tailscale & Network Lockdown

Networking and security setup for the 4-node Debian 13 cluster at INF/UFRGS (`thor-02` and `zagreus-01..03`).

## Why Tailscale

Operating on a shared university network imposes three constraints:

* **No router control:** Static DHCP reservations and external port forwarding are unavailable.
* **Dynamic LAN IPs:** Local IP addresses can change after reboots, breaking static Ray and Spark cluster configurations.
* **Shared LAN exposure:** Multiple labs share the network, so cluster nodes must not expose open ports to campus traffic.

Tailscale builds a private WireGuard mesh across all 4 active nodes and client machines, assigning each node a persistent `100.x.y.z` IP and enabling Tailscale SSH without opening physical Ethernet ports.

## Cluster Inventory

All active nodes run Debian 13 (headless SSH-only on `zagreus-01..03`; lightweight XFCE on `thor-02`).

| Hostname | Tailscale IP | Role |
|---|---|---|
| `thor-02` | `100.106.57.105` | Coordinator (Ray Head / Spark Master / SeaweedFS Master) |
| `zagreus-01` | `100.111.234.100` | Worker |
| `zagreus-02` | `100.124.193.87` | Worker |
| `zagreus-03` | `100.92.15.99` | Worker |

> **Note:** `thor-01` (`100.76.228.16`) was originally the coordinator node but was dropped due to [faulty RAM](Thor-01-Faulty-RAM), and `mithras-01` (`100.83.26.41`) / `mithras-02` (`100.74.208.127`) were dropped because they were too slow.

## Node Setup

### Reusable Auth Key

To enroll headless machines without interactive browser logins, generate a **reusable, pre-approved auth key** (`tskey-auth-...`) in the Tailscale Admin Console (`Settings -> Keys`).

### Hostname & Tailscale Install

Set the short hostname (for clean MagicDNS registration) and install Tailscale and `ufw` on each machine:

```bash
sudo hostnamectl set-hostname <HOSTNAME>
sudo apt update && sudo apt install -y curl ufw
curl -fsSL https://tailscale.com/install.sh | sh
```

### Headless Enrollment & Tailscale SSH

Join the tailnet with the reusable key and enable Tailscale SSH:

```bash
sudo tailscale up --auth-key=<REUSABLE_KEY>
sudo tailscale set --ssh
tailscale status
```

### Local Firewall Lockdown (UFW)

After verifying the node's `100.x.y.z` IP, drop all incoming traffic on the physical Ethernet interface and allow traffic only on `tailscale0`:

```bash
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow in on tailscale0
sudo ufw --force enable
```

### Additional Host Settings

* **Prevent sleep on XFCE node (`thor-02`):** Mask systemd sleep targets so idle desktop sessions never suspend compute nodes:
  ```bash
  sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
  ```
* **Key expiry:** Disable key expiry for all active nodes in the Tailscale Admin Console (`Machines`) so nodes do not disconnect after 180 days.

## Troubleshooting

* **Missing system DNS on minimal Debian 13:** After rebooting `zagreus-01`, `tailscale status` reported MagicDNS inactive because `/etc/resolv.conf` had no upstream DNS servers.
  * **Fix:** Ensure the physical Ethernet interface uses DHCP in `/etc/network/interfaces` (or add fallback nameservers such as `1.1.1.1` / `8.8.8.8` to `/etc/resolv.conf` and restart `tailscaled`) so `apt`, `docker pull`, and MagicDNS resolve properly.

## See Also

* [SeaweedFS](SeaweedFS)
* [Benchmark Protocol](Benchmark-Protocol)
* [Ray](Ray)
* [Spark](Spark)
