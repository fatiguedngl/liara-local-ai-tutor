#!/bin/bash
# Execution (from the repository root, after running `docker build --target artifacts -o dist .`):
#   docker run --rm --privileged -v "$PWD":/work -w /work debian:trixie bash live/build-iso.sh
# Expects: dist/bin/*, assets/models/*.gguf, assets/red_cross.db
set -euo pipefail

apt-get update
apt-get install -y --no-install-recommends live-build ca-certificates

rm -rf /tmp/iso && mkdir /tmp/iso && cd /tmp/iso

# amd64 is required: the N2815 is 64-bit, so an i386 image is not needed.
# noautologin disables the default live-config autologin (as user 'user') — we need root access instead.
lb config \
  --distribution trixie \
  --architectures amd64 \
  --binary-images iso-hybrid \
  --debian-installer none \
  --memtest none \
  --apt-indices false \
  --bootappend-live "boot=live components quiet noautologin"

mkdir -p config/package-lists
cat > config/package-lists/ai.list.chroot <<'EOF'
kbd
console-setup
xfonts-terminus
sqlite3
pciutils
curl
firmware-linux-free
EOF

R=config/includes.chroot
mkdir -p $R/opt/ai/bin $R/opt/ai/models $R/opt/ai/db \
         $R/etc/profile.d $R/etc/systemd/system/getty@tty1.service.d

cp /work/dist/bin/* $R/opt/ai/bin/
cp /work/assets/models/*.gguf $R/opt/ai/models/
cp /work/assets/red_cross.db $R/opt/ai/db/
cp /work/live/start-ai.sh $R/etc/profile.d/start-ai.sh
chmod +x $R/opt/ai/bin/* $R/etc/profile.d/start-ai.sh

# Autologin root on tty1
cat > $R/etc/systemd/system/getty@tty1.service.d/autologin.conf <<'EOF'
[Service]
ExecStart=
ExecStart=-/sbin/agetty --autologin root --noclear %I $TERM
EOF

lb build
cp -v live-image-amd64.hybrid.iso /work/sovereign-ai.iso
