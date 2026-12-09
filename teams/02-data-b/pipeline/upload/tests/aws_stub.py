"""Offline `aws` stub: a folder (STUB_BUCKET) is the bucket. STUB_MODE picks a failure; STUB_LOG gets one line per call ("op<TAB>key")."""
import textwrap

STUB = textwrap.dedent('''\
    #!/usr/bin/env python3
    import base64, hashlib, json, os, pathlib, sys
    a = sys.argv[1:]
    if a[:2] == ["--profile", "p"]: a = a[2:]
    store = pathlib.Path(os.environ["STUB_BUCKET"]); store.mkdir(exist_ok=True)
    mode = os.environ.get("STUB_MODE", "")
    def opt(name): return a[a.index(name) + 1]
    def obj(key): return store / key.replace("/", "__")
    def log(op, key=""):
        if os.environ.get("STUB_LOG"):
            with open(os.environ["STUB_LOG"], "a") as f: f.write(op + "\\t" + key + "\\n")
    if a[:2] == ["sts", "get-caller-identity"]: print("{}"); sys.exit(0)
    if a[:2] == ["s3", "ls"]: sys.exit(1)
    if a[:2] == ["s3api", "head-object"]:
        log("head", opt("--key"))
        if mode == "head403": print("An error occurred (403) when calling the HeadObject operation: Forbidden", file=sys.stderr); sys.exit(254)
        if mode == "neterr": print("Could not connect to the endpoint URL", file=sys.stderr); sys.exit(255)
        o = obj(opt("--key"))
        if not o.exists(): print("An error occurred (404) when calling the HeadObject operation: Not Found", file=sys.stderr); sys.exit(254)
        d = o.read_bytes(); out = {"ContentLength": len(d)}
        if mode != "nochecksum": out["ChecksumSHA256"] = base64.b64encode(hashlib.sha256(d).digest()).decode()
        print(json.dumps(out)); sys.exit(0)
    if a[:2] == ["s3api", "put-object"]:
        log("put", opt("--key"))
        if "--if-none-match" not in a: print("put without If-None-Match", file=sys.stderr); sys.exit(2)
        if mode == "deny": print("An error occurred (AccessDenied) when calling the PutObject operation: Access Denied", file=sys.stderr); sys.exit(1)
        o = obj(opt("--key"))
        if mode in ("race_same", "race_diff") and not o.exists():     # another writer wins between our HEAD and PUT
            o.write_bytes(pathlib.Path(os.environ["STUB_RACE_FILE"]).read_bytes())
        if o.exists(): print("An error occurred (PreconditionFailed) (412)", file=sys.stderr); sys.exit(1)
        o.write_bytes(pathlib.Path(opt("--body")).read_bytes()); sys.exit(0)
    if a[:2] == ["s3", "cp"]:
        src, dst = [x for x in a[2:] if not x.startswith("--")][:2]
        log("get", src.split("/", 3)[3])
        if mode == "get_fail": print("download failed", file=sys.stderr); sys.exit(1)
        pathlib.Path(dst).write_bytes(obj(src.split("/", 3)[3]).read_bytes()); sys.exit(0)
    sys.exit(2)
''')
