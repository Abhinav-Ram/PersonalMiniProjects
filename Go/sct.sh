#!/bin/sh

[ -f "$1" ] || { echo "File not found: $1"; exit 1; }

go build -o app "$1" && ./app