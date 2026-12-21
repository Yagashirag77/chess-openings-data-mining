"""Copy at most N games from an existing PGN; never downloads data."""
import argparse
from pathlib import Path
import chess.pgn

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--limit',type=int,default=1000)
    args=parser.parse_args()
    if args.limit<1: parser.error('--limit must be positive')
    if args.input.resolve()==args.output.resolve(): parser.error('input and output must be different')
    count=0
    with args.input.open(encoding='utf-8-sig',errors='replace') as source, args.output.open('w',encoding='utf-8') as dest:
        while count<args.limit:
            game=chess.pgn.read_game(source)
            if game is None: break
            print(game,file=dest,end='\n\n'); count+=1
    print(f'{count} parties copiées. Échantillon initial séquentiel, non aléatoire.')

if __name__=='__main__': main()
