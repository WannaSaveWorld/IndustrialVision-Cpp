import argparse
from pathlib import Path
from .data import prepare_neu
from .model import train, export_onnx

def main():
    p=argparse.ArgumentParser(description='IndustrialVision reproducible model lifecycle')
    s=p.add_subparsers(dest='command',required=True)
    d=s.add_parser('prepare');d.add_argument('source');d.add_argument('dest');d.add_argument('--seed',type=int,default=42)
    t=s.add_parser('train');t.add_argument('dataset');t.add_argument('--epochs',type=int,default=60);t.add_argument('--size',type=int,default=320);t.add_argument('--batch',type=int,default=16)
    e=s.add_parser('export');e.add_argument('weights');e.add_argument('--size',type=int,default=320)
    a=p.parse_args()
    if a.command=='prepare':print('Prepared',len(prepare_neu(a.source,a.dest,a.seed)))
    elif a.command=='train':train(a.dataset,a.epochs,a.size,a.batch)
    else:print(export_onnx(a.weights,a.size))

if __name__=='__main__':main()
