#!/usr/bin/env bash
# Shows what is using the card now (read only). Run it before a measurement.
D=$(dirname "$(grep -lsE '^0x(7340|7341|7347|734f)$' /sys/class/drm/card?/device/device | head -1)"); H=$(ls -d "$D"/hwmon/hwmon* | head -1)
snap() { for p in /proc/[0-9]*; do for f in "$p"/fdinfo/*; do awk -v P="${p#/proc/}" '/^drm-client-id/{c=$2} /^drm-engine-(gfx|compute|dec|enc)/{t+=$2} END{if(c!="")printf "%s %s %.0f\n",c,P,t}' "$f" 2>/dev/null; done; done | sort -u -k1,1; }
a=$(snap); sleep 3; b=$(snap)
echo "busy $(cat "$D/gpu_busy_percent")%  VRAM $(( $(cat "$D/mem_info_vram_used")/1048576 )) MB  $(( $(cat "$H/temp1_input")/1000 )) C  sclk $(grep -h '\*' "$D/pp_dpm_sclk" | tr -d '\n')  mclk $(grep -h '\*' "$D/pp_dpm_mclk")"
join <(echo "$a") <(echo "$b") | awk '{d=($5-$3)/3e9*100; if(d>0.3) printf "%.1f%% %s\n",d,$2}' | sort -rn | head -5 | while read -r pc pid; do echo "  $pc  $(cat "/proc/$pid/comm" 2>/dev/null)"; done
