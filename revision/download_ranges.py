"""Fetch immutable-sized public release assets with bounded concurrent range requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess

def main():
    p=argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("dest",type=Path)
    p.add_argument("--size",type=int,required=True)
    p.add_argument("--jobs",type=int,default=12)
    p.add_argument("--chunk",type=int,default=2097152)
    args=p.parse_args()
    dest=args.dest.resolve()
    parts=dest.parent/(dest.name+".parts")
    parts.mkdir(parents=True,exist_ok=True)

    def fetch(start):
        stop=min(start+args.chunk,args.size)-1
        expected=stop-start+1
        part=parts/str(start)
        if part.is_file() and part.stat().st_size==expected:
            return part
        segment=part.with_suffix(".next")
        head=part.with_suffix(".headers")
        for _ in range(6):
            completed=part.stat().st_size if part.exists() else 0
            if completed > expected:
                part.unlink()
                completed=0
            result=subprocess.run(["curl.exe","-fsSL","--max-time","105","--range",
                                   f"{start+completed}-{stop}","-D",str(head),"-w","%{http_code}",
                                   "-o",str(segment),args.url],capture_output=True,text=True)
            wanted=f"content-range: bytes {start+completed}-{stop}/{args.size}"
            if result.stdout=="206" and head.exists() and wanted in head.read_text().lower():
                if segment.exists() and 0<segment.stat().st_size<=expected-completed:
                    with part.open("ab") as out:
                        out.write(segment.read_bytes())
            if part.exists() and part.stat().st_size==expected:
                return part
        raise RuntimeError(f"Range {start}-{stop}: {result.stderr[-150:]} HTTP={result.stdout}")

    digest=hashlib.sha256()
    partial=dest.with_suffix(dest.suffix+".partial")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, partial.open("wb") as output:
        for i,part in enumerate(pool.map(fetch,range(0,args.size,args.chunk)),1):
            content=part.read_bytes()
            output.write(content)
            digest.update(content)
            if i%10==0:
                print(f"{dest.name}: {output.tell()}/{args.size}",flush=True)
    if partial.stat().st_size!=args.size:
        raise ValueError("Unexpected payload size")
    os.replace(partial,dest)
    print(f"sha256={digest.hexdigest()}",flush=True)

if __name__=="__main__":
    main()
