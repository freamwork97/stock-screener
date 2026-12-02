#!/usr/bin/env python3
import sys
common = open("common.js", encoding="utf-8").read()
body = open(sys.argv[1], encoding="utf-8").read()
open("_combined.js", "w", encoding="utf-8").write(common + "\n" + body)
