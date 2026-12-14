#!/bin/sh
# Swift-Qwen4 IQ3_S server: ./server.sh [start|stop|status]
PROFILE=launch-swift-iq3_s-128k
STRATA="$HOME/.local/bin/strata"

case "${1:-start}" in
    start)  set -- start --profile "$PROFILE" --wait 600 ;;
    stop)   set -- stop --profile "$PROFILE" ;;
    status) set -- status --profile "$PROFILE" ;;
    *)      echo "Usage: $0 [start|stop|status]" >&2; exit 2 ;;
esac

# Sessions opened before the user joined the "render" group (an old tmux, for example) cannot see the card.
if id -nG | grep -qw render; then
    exec "$STRATA" runtime "$@"
else
    exec sg render -c "$STRATA runtime $*"
fi
