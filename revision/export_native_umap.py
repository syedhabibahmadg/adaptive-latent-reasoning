"""Export the held-out latent vectors used for the optional UMAP projection."""
import json
from pathlib import Path
from argparse import ArgumentParser

def main():
 p=ArgumentParser()
 p.add_argument("--raw",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True)
 a=p.parse_args()
 rows=[r for r in map(json.loads,a.raw.read_text().splitlines()) if r["split"]=="test"][:40]
 a.out.write_text(json.dumps([{"item":r["id"],"exit":j,"features":r["trajectory"][j]["hidden_sample"]}
                              for r in rows for j in (0,5)]),encoding="utf-8")
if __name__=="__main__":main()
