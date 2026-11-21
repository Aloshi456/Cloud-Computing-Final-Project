#!/bin/sh
# Seed an empty data volume from the image, then hand off to the chip CLI.
set -e

DATA="${CHIP_DATA_DIR:-/data}"
if [ ! -f "$DATA/case_store.sqlite" ]; then
    echo "[chip] empty data dir $DATA: seeding from /opt/chip-seed" >&2
    cp -R /opt/chip-seed/. "$DATA/"
fi

exec chip "$@"
