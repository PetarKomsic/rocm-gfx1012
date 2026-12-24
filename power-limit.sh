#!/usr/bin/env bash
# Power limit of the card: fewer watts = cooler and quieter, at some cost in speed.
#   sudo ./power-limit.sh 90              until reboot
#   sudo ./power-limit.sh 90 permanent    also after each reboot (writes one udev rule)
#   sudo ./power-limit.sh reset           factory limit, removes the rule
#   ./power-limit.sh                      only show the state
RULE=/etc/udev/rules.d/90-rx5500-power-limit.rules
d=$(dirname "$(grep -lsE '^0x(7340|7341|7347|734f)$' /sys/class/drm/card?/device/device | head -1)")
h=$(ls -d "$d"/hwmon/hwmon* 2>/dev/null | head -1)
[ -n "$h" ] || { echo "No RX 5500 (Navi 14) found."; exit 1; }
min=$(( $(< "$h/power1_cap_min")/1000000 )) max=$(( $(< "$h/power1_cap_max")/1000000 )) factory=$(( $(< "$h/power1_cap_default")/1000000 ))
case $1 in
    "") ;;
    reset) w=$factory ;;
    *[!0-9]*) sed -n '2,6s/^# \{0,1\}//p' "$0"; exit 1 ;;
    *) w=$1; ((w >= min && w <= max)) || { echo "Allowed range: $min to $max W."; exit 1; } ;;
esac
if [ -n "$w" ]; then
    [ "$EUID" = 0 ] || { echo "Needs sudo: sudo $0 $*"; exit 1; }
    echo $((w*1000000)) > "$h/power1_cap" || exit 1
    [ "$1" != reset ] || rm -f "$RULE"
    [ "$2" != permanent ] || echo "ACTION==\"add\", SUBSYSTEM==\"hwmon\", ATTRS{vendor}==\"0x1002\", ATTRS{device}==\"$(< "$d/device")\", ATTR{power1_cap}=\"$((w*1000000))\"" > "$RULE"
fi
echo "limit $(( $(< "$h/power1_cap")/1000000 )) W (factory $factory, allowed $min to $max), after reboot: $([ -f "$RULE" ] && grep -oE '[0-9]+"$' "$RULE" | sed 's/000000"/ W/' || echo factory)"
echo "now: hotspot $(( $(< "$h/temp2_input")/1000 )) C, $(( $(< "$h/power1_average")/1000000 )) W, fan $(< "$h/fan1_input") rpm"
