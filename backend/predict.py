"""CLI for stage 15 causal A1/G6 inference on Sensor Logger ZIPs."""
import argparse,json
from pathlib import Path
from inference import infer, Predictor, FIELDS

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('recordings',nargs='+',type=Path);args=p.parse_args()
    for path in args.recordings:
        print(json.dumps(dict(recording=str(path),**infer(path.name,path.read_bytes())),ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
