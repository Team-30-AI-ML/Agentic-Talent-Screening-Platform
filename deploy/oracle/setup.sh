#!/usr/bin/env bash
# One-time setup of the Talent Screener sandbox on a fresh Oracle Cloud "Always Free" Ubuntu 24.04 VM (ARM or x86).
#
#   git clone --depth 1 https://github.com/asinzuar/Agentic-Talent-Screening-Platform.git
#   sudo bash Agentic-Talent-Screening-Platform/deploy/oracle/setup.sh            # https://<ip>.sslip.io
#   sudo bash Agentic-Talent-Screening-Platform/deploy/oracle/setup.sh --domain ats.example.org
#
# Installs Docker (Ubuntu archive), opens ports 80/443 in the VM firewall, installs /opt/ats (compose file,
# Caddyfile, .env) and a systemd timer that pulls newer images from ghcr.io every 5 minutes. Safe to re-run:
# an existing /opt/ats/.env is never overwritten.
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "Run with sudo." >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)"
dest=/opt/ats
domain=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --domain) domain="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

echo "== 1/5 Docker"
export DEBIAN_FRONTEND=noninteractive
echo "iptables-persistent iptables-persistent/autosave_v4 boolean true" | debconf-set-selections
echo "iptables-persistent iptables-persistent/autosave_v6 boolean true" | debconf-set-selections
apt-get update -q
apt-get install -y -q docker.io docker-compose-v2 iptables-persistent curl
systemctl enable --now docker

echo "== 2/5 Firewall (Oracle's Ubuntu image only lets SSH in)"
for port in 443 80; do
  iptables -C INPUT -p tcp --dport "$port" -m conntrack --ctstate NEW -j ACCEPT 2>/dev/null \
    || iptables -I INPUT -p tcp --dport "$port" -m conntrack --ctstate NEW -j ACCEPT
done
netfilter-persistent save >/dev/null

echo "== 3/5 Files in $dest"
install -d -m 755 "$dest"
install -m 644 "$here/compose.yml" "$dest/compose.yml"
install -m 644 "$here/Caddyfile" "$dest/Caddyfile"
install -d -o 10001 -g 10001 -m 750 "$dest/data"   # the image runs as uid 10001
install -d -m 700 "$dest/caddy-data" "$dest/caddy-config"

echo "== 4/5 Settings"
if [[ ! -f "$dest/.env" ]]; then
  if [[ -z "$domain" ]]; then
    ip="$(curl -4 -fsS https://api.ipify.org)"
    domain="${ip//./-}.sslip.io"   # free DNS name for the IP, so Caddy can get a real HTTPS certificate
  fi
  token="$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 40)"
  (umask 077 && cat > "$dest/.env" <<EOF
# Talent Screener sandbox settings (secret: never commit or share this file).
# After editing: sudo systemctl start ats-update
ATS_DOMAIN=${domain}
# edge = latest main merge; latest = latest release; or pin e.g. 0.2.0
ATS_VERSION=edge
OPENROUTER_API_KEY=
ATS_WORKFLOW_TOKENS={"recruiter":"${token}"}
EOF
  )
  echo "Created $dest/.env with a generated sign-in token for actor 'recruiter'."
else
  echo "Kept the existing $dest/.env."
fi
chmod 600 "$dest/.env"

echo "== 5/5 Auto-update timer and first start"
install -m 644 "$here/ats-update.service" "$here/ats-update.timer" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now ats-update.timer
systemctl start ats-update.service

site="$(sed -n 's/^ATS_DOMAIN=//p' "$dest/.env")"
cat <<EOF

Sandbox: https://${site}   (the HTTPS certificate takes up to a minute on first start)
Next:
  1. Put your OpenRouter key in $dest/.env (OPENROUTER_API_KEY=...), then: sudo systemctl start ats-update
  2. Sign-in token:  sudo sed -n 's/^ATS_WORKFLOW_TOKENS=//p' $dest/.env
  3. Logs:           cd $dest && sudo docker compose logs -f ats
Make sure the VCN security list allows ingress TCP 80 and 443 (Oracle console), or the site won't load.
EOF
