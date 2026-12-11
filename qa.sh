#!/bin/bash
# Runs a Node QA script with the browser libraries this VM lacks system-wide.
export LD_LIBRARY_PATH=$(cat /tmp/claude-5874/-data-gui/5019cc56-0734-4856-9f69-0b81085f8986/scratchpad/ldpath)
exec node "$@"
