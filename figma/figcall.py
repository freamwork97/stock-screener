#!/usr/bin/env python3
import json, subprocess, sys

FILE = "OoQse6GezDjPkNMWmdX1q1"

def call(code_file, desc):
    code = open(code_file, encoding="utf-8").read()
    args = {"fileKey": FILE, "code": code, "description": desc,
            "skillNames": "resource:figma-use,resource:figma-generate-design"}
    p = subprocess.run(["/opt/hatch/bin/figma", "call-tool", "--name", "use_figma",
                        "--arguments-json", json.dumps(args)],
                       capture_output=True, text=True, timeout=300)
    print(p.stdout[:4000])
    if p.stderr:
        print("STDERR:", p.stderr[:1000])

if __name__ == "__main__":
    call(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "build screen")
