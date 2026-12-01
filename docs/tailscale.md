# Tailscale & Network Lockdown - UFRGS Cluster

Notes on how I set up the networking and security layer for my 7-node cluster at INF/UFRGS (`thor`, `zagreus`, and `mithras` machines).

## Why Tailscale?

Since these machines are on the university network, I hit a few constraints:

- **No router control:** I can't set static DHCP reservations or do port forwarding to SSH in from outside the uni.
    
- **Dynamic IPs:** Local LAN IPs can change after a reboot, which would break Spark/Ray configs.
    
- **Shared network:** There are multiple labs on the same network, and I don't want these desktops exposed to random port scans or other people on the LAN.
    

Using Tailscale solves all of this by creating a private WireGuard mesh between the machines and my laptop, giving each node a persistent `100.x.y.z` IP and built-in SSH without opening anything to the campus network.

## Cluster Inventory

All nodes are running Debian 13 (headless SSH-only on `zagreus` and `mithras`, lightweight XFCE on `thor-01` and `thor-02`).

| Hostname     | Tailscale IP      | Role                                                     |
| ------------ | ----------------- | -------------------------------------------------------- |
| `thor-01`    | `100.76.228.16`   | Coordinator (Ray Head / Spark Master / SeaweedFS Master) |
| `thor-02`    | `100.106.57.105`  | Worker                                                   |
| `zagreus-01` | `100.111.234.100` | Worker                                                   |
| `zagreus-02` | `100.124.193.87`  | Worker                                                   |
| `zagreus-03` | `100.92.15.99`    | Worker                                                   |
| `mithras-01` | `100.83.26.41`    | Worker                                                   |
| `mithras-02` | `100.74.208.127`  | Worker                                                   |

## What I Did on Each Machine

### 1. Reusable Auth Key

Instead of dealing with browser login links on 5 headless machines, I went to the Tailscale Admin Console (`Settings -> Keys`) and generated a **reusable, pre-approved auth key** (`tskey-auth-...`).

### 2. Hostname & Tailscale Install

On each machine, I set the short hostname (so MagicDNS registers clean names) and installed Tailscale along with `ufw`:

```
sudo hostnamectl set-hostname <HOSTNAME>
sudo apt update && sudo apt install -y curl ufw
curl -fsSL https://tailscale.com/install.sh | sh
```

### 3. Headless Enrollment & Tailscale SSH

Connected each node to my tailnet using the reusable key and turned on Tailscale's built-in SSH server:

```
sudo tailscale up --auth-key=<MY_REUSABLE_KEY>
sudo tailscale set --ssh
tailscale status
```

### 4. Locking Down the Local Firewall (UFW)

Once I confirmed the machine had its `100.x.y.z` IP, I blocked all incoming traffic on the physical Ethernet interface so the machines are completely invisible on the UFRGS LAN, allowing traffic only through `tailscale0`:

```
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow in on tailscale0
sudo ufw --force enable
```

### 5. Extra Tweaks

- **Preventing sleep on XFCE nodes (`thor-01` & `thor-02`):** Masked the systemd sleep targets so the desktop environment never suspends the machines when idle:
    
    ```
    sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
    ```
    
- **Key Expiry:** In the Tailscale Admin Console (`Machines`), I disabled key expiry for all 7 nodes so they don't get disconnected after 180 days.
    

## Troubleshooting / Gotchas

- **Missing System DNS on Minimal Debian 13:** After rebooting `zagreus-01`, `tailscale status` showed a health check warning saying MagicDNS was inactive because `/etc/resolv.conf` had no upstream DNS servers configured.
    
    - **Fix:** Make sure the physical Ethernet interface is configured for DHCP in `/etc/network/interfaces` (or add fallback nameservers like `1.1.1.1` / `8.8.8.8` to `/etc/resolv.conf` and restart `tailscaled`) so `apt`, `docker pull`, and MagicDNS hostnames resolve properly.