#!/bin/sh
set -eu

src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$HOME/bin"
for name in openroad-chipbench yosys-chipbench klayout-chipbench \
            dreamplace-chipbench chipbench-make ppaplace-generate \
            ppaplace-grt run-training-corpus run-training-labels \
            run-label-fidelity-corpus run-reproduction-finalizer \
            run-reproduction-watchdog run-fidelity-preflight-queue \
            run-mor1kx-halo15-b200-recovery \
            run-mor1kx-certified-routing-handoff reproduction-status; do
    install -m 0755 "$src/$name" "$HOME/bin/$name"
done
install -m 0644 "$src/chipbench-env.sh" "$HOME/bin/chipbench-env.sh"
mkdir -p "$HOME/.config/systemd/user"
install -m 0644 "$src/ppaplace-reproduction-watchdog.service" \
    "$HOME/.config/systemd/user/ppaplace-reproduction-watchdog.service"
install -m 0644 "$src/ppaplace-reproduction-finalizer.service" \
    "$HOME/.config/systemd/user/ppaplace-reproduction-finalizer.service"
install -m 0644 "$src/ppaplace-label-fidelity-corpus.service" \
    "$HOME/.config/systemd/user/ppaplace-label-fidelity-corpus.service"
install -m 0644 "$src/ppaplace-training-label-lane@.service" \
    "$HOME/.config/systemd/user/ppaplace-training-label-lane@.service"
install -m 0644 "$src/ppaplace-training.slice" \
    "$HOME/.config/systemd/user/ppaplace-training.slice"
install -m 0644 "$src/ppaplace-fidelity-preflight-queue.service" \
    "$HOME/.config/systemd/user/ppaplace-fidelity-preflight-queue.service"
install -m 0644 "$src/ppaplace-mor1kx-halo15-b200-recovery.service" \
    "$HOME/.config/systemd/user/ppaplace-mor1kx-halo15-b200-recovery.service"
install -m 0644 "$src/ppaplace-mor1kx-certified-routing-handoff.service" \
    "$HOME/.config/systemd/user/ppaplace-mor1kx-certified-routing-handoff.service"
if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload
fi
echo "Installed native workflow launchers in $HOME/bin"
